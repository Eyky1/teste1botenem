from __future__ import annotations
import asyncio
import io
import logging
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from telegram import InputFile, ReplyKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.error import BadRequest
from telegram.ext import Application, CommandHandler, ContextTypes, ConversationHandler, MessageHandler, filters
from telegram.request import HTTPXRequest

from ai_service import (
    AIServiceError,
    EIXOS_REDACAO_OPCOES,
    EXEMPLOS_PERGUNTAS_RESUMO_PADRAO,
    FILA_GEMINI,
    MAX_BYTES_MIDIA_GEMINI,
    MENSAGEM_SERVIDOR_OCUPADO,
    MENSAGEM_VIP_APROVA800,
    NOME_BOT,
    VERSAO_CACHE_RESUMO,
    anexar_menu_rodape,
    mensagem_erro_provedor,
    corrigir_questoes_estruturadas_midia,
    corrigir_questoes_estruturadas_texto,
    corrigir_redacao_estruturada_midia,
    corrigir_redacao_estruturada_texto,
    _nota_para_faixa_redacao,
    gerar_resumo_aprofundado_subtopicos,
    montar_mensagem_menu_rapido,
)
from database import (
    buscar_resumo_cache,
    estornar_uso_pesado,
    garantir_usuario,
    init_db,
    limpar_estado_simulado_lote,
    obter_id_documento_telegram,
    remover_id_documento_telegram,
    registrar_correcao_redacao,
    registrar_uso_pesado,
    salvar_id_documento_telegram,
    salvar_estado_simulado_lote,
)
from simulado_pdf import (
    MAX_QUESTOES,
    MAX_SIMULADO,
    MIN_QUESTOES,
    MIN_SIMULADO,
    TAMANHO_LOTE_SIMULADO,
    SimuladoError,
    gerar_proposta_redacao_pdf,
    gerar_questoes_pdf,
    gerar_simulado_pdf,
    montar_pdf_correcao_questoes,
    montar_pdf_correcao_redacao,
    montar_pdf_resumo_de_dados,
    questoes_compartilhadas_disponiveis,
    resolver_nivel_dificuldade,
    validar_quantidade_simulado,
)

load_dotenv()

for _logger_name in ("httpx", "httpcore", "urllib3", "google_genai", "google_genai.models"):
    _lg = logging.getLogger(_logger_name)
    _lg.setLevel(logging.ERROR if "google_genai" in _logger_name else logging.WARNING)
    _lg.propagate = False

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    stream=sys.stdout,
)
logger = logging.getLogger("Aprova800Bot")

USUARIOS_EM_PROCESSO: set[int] = set()
INTERVALO_STATUS_SEGUNDOS = 10
MAX_TEXTO_TELEGRAM = 4096
MAX_LEGENDA_TELEGRAM = 1024
MAX_DOCUMENTO_TELEGRAM = 50 * 1024 * 1024
RODAPE_MENU = "\n\nUse /menu para voltar ao menu."


def _config_inteiro_ambiente(nome: str, padrao: int, minimo: int) -> int:
    valor = os.environ.get(nome, str(padrao))
    try:
        resultado = int(valor)
    except ValueError as exc:
        raise RuntimeError(f"{nome} precisa ser um inteiro maior ou igual a {minimo}.") from exc
    if resultado < minimo:
        raise RuntimeError(f"{nome} precisa ser maior ou igual a {minimo}.")
    return resultado


LIMITE_SIMULADOS_DIARIO = _config_inteiro_ambiente(
    "LIMITE_SIMULADOS_DIARIO",
    3,
    1,
)
COOLDOWN_SIMULADO_SEGUNDOS = _config_inteiro_ambiente(
    "COOLDOWN_SIMULADO_SEGUNDOS",
    60,
    0,
)
LIMITE_CORRECOES_REDACAO_DIARIO = _config_inteiro_ambiente(
    "LIMITE_CORRECOES_REDACAO_DIARIO",
    5,
    1,
)
COOLDOWN_CORRECAO_REDACAO_SEGUNDOS = _config_inteiro_ambiente(
    "COOLDOWN_CORRECAO_REDACAO_SEGUNDOS",
    60,
    0,
)

(
    AGUARDANDO_OPCAO_MENU,
    CRONO_PERIODO,
    SIMULADO_TEMA,
    SIMULADO_QTD,
    SIMULADO_NIVEL,
    SIMULADO_LOTE_CONFIRMAR,
    QUESTOES_TEMA,
    QUESTOES_QTD,
    QUESTOES_NIVEL,
    RESUMO_TEMA,
    PROPOSTA_TEMA,
    REDACAO_TEMA,
    REDACAO_ENVIO,
    CORRECAO_QUESTOES_ENVIO,
) = range(14)

TECLADO_MENU = ReplyKeyboardMarkup(
    [
        ["📅 Cronogramas prontos", "📝 Simulado PDF"],
        ["❓ Questões PDF", "📚 Resumo PDF"],
        ["✍️ Proposta Redação", "🔍 Corrigir Redação"],
        ["🧩 Corrigir Questões", "💎 VIP Aprova 800+"],
        ["/menu"],
    ],
    resize_keyboard=True,
)
TECLADO_NIVEL = ReplyKeyboardMarkup([["Fácil", "Médio"], ["Difícil", "Misto"], ["/menu"]], resize_keyboard=True)
TECLADO_PROXIMO_LOTE = ReplyKeyboardMarkup([["Quero o próximo lote"], ["/menu"]], resize_keyboard=True)

DIR_CRONOGRAMAS_PRONTOS = Path(__file__).resolve().parent / "cronogramas_prontos"
PERIODOS_CRONOGRAMAS_PRONTOS = (
    ("15 dias", "15_dias"),
    ("1 mês", "01_mes"),
    ("2 meses", "02_meses"),
    ("3 meses", "03_meses"),
    ("4 meses", "04_meses"),
    ("5 meses", "05_meses"),
    ("6 meses", "06_meses"),
    ("7 meses", "07_meses"),
    ("8 meses", "08_meses"),
    ("9 meses", "09_meses"),
    ("10 meses", "10_meses"),
    ("11 meses", "11_meses"),
)

CATALOGO_CRONOGRAMAS_PRONTOS: dict[str, Path] = {}
LINHAS_TECLADO_CRONOGRAMAS: list[list[str]] = []
for _periodo, _arquivo_periodo in PERIODOS_CRONOGRAMAS_PRONTOS:
    _rotulo_completo = f"{_periodo} completo"
    _rotulo_foco = f"{_periodo} foco — o que mais cai"
    CATALOGO_CRONOGRAMAS_PRONTOS[_rotulo_completo.casefold()] = (
        DIR_CRONOGRAMAS_PRONTOS / "Completo" / f"Aprova800_{_arquivo_periodo}.pdf"
    )
    CATALOGO_CRONOGRAMAS_PRONTOS[_rotulo_foco.casefold()] = (
        DIR_CRONOGRAMAS_PRONTOS / "Foco" / f"Aprova800_FOCO_{_arquivo_periodo}.pdf"
    )
    LINHAS_TECLADO_CRONOGRAMAS.append([_rotulo_completo, _rotulo_foco])

TECLADO_CRONOGRAMAS_PRONTOS = ReplyKeyboardMarkup(
    LINHAS_TECLADO_CRONOGRAMAS + [["/cancelar"], ["/menu"]],
    resize_keyboard=True,
)


def _limpar_nome_arquivo(texto: str) -> str:
    # Sem normalizar, "Função quadrática 🔥" virava "Fun_o_quadr_tica" e um tema
    # só de emoji gerava nome vazio (arquivo "simulado__10q.pdf").
    sem_acento = unicodedata.normalize("NFKD", str(texto or ""))
    ascii_texto = sem_acento.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", ascii_texto.strip().lower())
    return slug[:45].strip("_-") or "aprova800"


def _sem_acento(texto: str) -> str:
    normalizado = unicodedata.normalize("NFKD", str(texto or ""))
    return normalizado.encode("ascii", "ignore").decode("ascii").lower()


def _texto_entrada(update: Update, limite: int = 300) -> str:
    mensagem = getattr(update, "message", None)
    texto = getattr(mensagem, "text", None) or ""
    return " ".join(str(texto).split())[:limite]


def _truncar_com_rodape(texto: str, limite: int) -> str:
    completo = anexar_menu_rodape(str(texto or ""))
    if len(completo) <= limite:
        return completo
    base = str(texto or "").rstrip()
    if base.endswith(RODAPE_MENU.strip()):
        base = base[: -len(RODAPE_MENU.strip())].rstrip()
    espaco = max(0, limite - len(RODAPE_MENU) - 1)
    return base[:espaco].rstrip() + "…" + RODAPE_MENU


def _legenda(texto: str) -> str:
    return _truncar_com_rodape(texto, MAX_LEGENDA_TELEGRAM)


async def _adquirir_usuario(user_id: int) -> bool:
    # Sem await entre checar e adicionar, isto já é atômico no event loop.
    # Um asyncio.Lock global criado no import quebra fora do loop (Python 3.9)
    # e, se o handler fosse cancelado esperando a trava, o usuário ficava preso.
    if user_id in USUARIOS_EM_PROCESSO:
        return False
    USUARIOS_EM_PROCESSO.add(user_id)
    return True


async def _liberar_usuario(user_id: int) -> None:
    USUARIOS_EM_PROCESSO.discard(user_id)


async def _enviar_texto(update: Update, texto: str, teclado: ReplyKeyboardMarkup | None = None) -> None:
    mensagem = getattr(update, "message", None)
    texto_final = _truncar_com_rodape(texto, MAX_TEXTO_TELEGRAM)
    markup = teclado if teclado is not None else TECLADO_MENU
    if mensagem:
        await mensagem.reply_text(texto_final, reply_markup=markup)
        return
    chat = getattr(update, "effective_chat", None)
    if chat is not None:
        await chat.send_message(texto_final, reply_markup=markup)


async def _enviar_acao(update: Update) -> None:
    """send_action é cosmético: se falhar, não pode impedir a entrega."""
    try:
        mensagem = getattr(update, "message", None)
        chat = getattr(mensagem, "chat", None)
        if chat is not None:
            await chat.send_action(ChatAction.UPLOAD_DOCUMENT)
    except Exception:
        logger.debug("Falha ao enviar ação de upload.", exc_info=True)


async def _estornar_limite(user_id: int | None, comando: str | None) -> None:
    if user_id is None or not comando:
        return
    try:
        await asyncio.to_thread(estornar_uso_pesado, user_id, comando)
    except Exception:
        logger.exception(
            "Falha ao estornar limite | user_id=%s comando=%s", user_id, comando
        )


async def _executar_db_seguro(func: Callable[..., Any], *args: Any) -> bool:
    """Escrita auxiliar no banco não pode derrubar um fluxo já concluído."""
    try:
        await asyncio.to_thread(func, *args)
        return True
    except Exception:
        logger.exception("Falha em escrita auxiliar no banco: %s", getattr(func, "__name__", func))
        return False


def _mensagem_erro_operacao(erro: Exception) -> str:
    if isinstance(erro, (AIServiceError, SimuladoError)):
        return str(erro)
    return mensagem_erro_provedor(erro)


def _formatar_tempo_espera(segundos: int) -> str:
    minutos, restante = divmod(max(0, segundos), 60)
    if minutos and restante:
        return f"{minutos} min {restante} s"
    if minutos:
        return f"{minutos} min"
    return f"{restante} s"


async def _validar_limite_pedido(
    update: Update,
    comando: str,
    limite_diario: int,
    cooldown_segundos: int,
) -> bool:
    user = update.effective_user
    if user is None:
        await _enviar_texto(update, "Não consegui identificar sua conta. Tente novamente.")
        return False
    try:
        permitido, motivo, espera, restante = await asyncio.to_thread(
            registrar_uso_pesado,
            user.id,
            comando,
            cooldown_segundos,
            limite_diario,
        )
    except Exception:
        logger.exception(
            "Falha ao validar limite de uso | user_id=%s comando=%s",
            user.id,
            comando,
        )
        await _enviar_texto(update, "Não consegui validar seu limite agora. Tente novamente.")
        return False
    if permitido:
        return True
    if motivo == "cooldown":
        mensagem = (
            f"⏱️ Aguarde {_formatar_tempo_espera(espera)} antes de enviar outro "
            f"{'simulado' if comando == 'simulado' else 'pedido de correção de redação'}."
        )
    elif motivo == "limite_diario":
        mensagem = (
            f"Você atingiu o limite de {limite_diario} "
            f"{'simulados' if comando == 'simulado' else 'correções de redação'} hoje. "
            f"Tente novamente em {_formatar_tempo_espera(espera)}."
        )
    else:
        logger.error("Motivo desconhecido ao aplicar limite IA: comando=%s motivo=%s", comando, motivo)
        await _enviar_texto(update, "Não foi possível validar o limite do pedido. Tente novamente.")
        return False
    logger.info(
        "Pedido limitado | user_id=%s comando=%s motivo=%s espera_s=%s restante=%s",
        user.id,
        comando,
        motivo,
        espera,
        restante,
    )
    await _enviar_texto(update, mensagem)
    return False


async def _questoes_estao_em_cache(
    update: Update,
    user_id: int | None,
    tema: str,
    nivel: str,
    quantidade: int,
) -> bool | None:
    try:
        return await asyncio.to_thread(
            questoes_compartilhadas_disponiveis,
            user_id,
            tema,
            nivel,
            quantidade,
        )
    except Exception:
        logger.exception(
            "Falha ao consultar o cache de questões | user_id=%s tema=%s",
            user_id,
            tema[:120],
        )
        await _enviar_texto(
            update,
            "Não consegui consultar o banco de questões agora. Tente novamente em instantes.",
        )
        return None


async def _executar_com_fila_sob_demanda(
    update: Update,
    func: Callable[[], Any],
    lotes: int = 1,
    tipo: str = "geração IA",
    payload: dict[str, Any] | None = None,
    cache_hit: bool = False,
    comando_limite: str | None = None,
):
    msg = getattr(update, "message", None)
    user = getattr(update, "effective_user", None)
    if not msg or not user:
        # O limite já pode ter sido registrado antes desta chamada.
        await _estornar_limite(getattr(user, "id", None), comando_limite)
        return None, False

    if not await _adquirir_usuario(user.id):
        await _estornar_limite(user.id, comando_limite)
        await _enviar_texto(update, "⏳ Já estou finalizando seu pedido anterior. Não requisite nada nem envie novas mensagens enquanto isso.")
        return None, False

    async def _notificar_sobrecarga(posicao: int, eta_s: int) -> None:
        try:
            await msg.reply_text(
                _truncar_com_rodape(
                    f"⏳ Seu pedido foi recebido e entrou na fila "
                    f"(posição {posicao} • tempo estimado: ~{eta_s}s).\n"
                    "Não envie outro pedido enquanto este estiver sendo processado.",
                    MAX_TEXTO_TELEGRAM,
                )
            )
        except Exception:
            logger.debug("Falha ao avisar posição na fila.", exc_info=True)

    inicio = time.perf_counter()
    logger.info(
        "Pedido iniciado | user_id=%s tipo=%s fila=%s",
        user.id,
        tipo,
        FILA_GEMINI.pendentes,
    )
    try:
        if cache_hit:
            logger.info(
                "cache_hit pedido | user_id=%s tipo=%s",
                user.id,
                tipo,
            )
            resultado = await asyncio.to_thread(func)
        else:
            resultado = await FILA_GEMINI.executar(
                func=func,
                lotes=lotes,
                on_sobrecarga=_notificar_sobrecarga,
                max_tentativas=3,
                tipo=tipo,
                user_id=user.id,
                payload=payload or {},
            )
        logger.info(
            "Pedido concluído | user_id=%s tipo=%s duração=%.1fs",
            user.id,
            tipo,
            time.perf_counter() - inicio,
        )
        return resultado, True
    except asyncio.CancelledError:
        await asyncio.shield(_estornar_limite(user.id, comando_limite))
        raise
    except Exception as exc:
        logger.exception(
            "Pedido falhou | user_id=%s tipo=%s duração=%.1fs",
            user.id,
            tipo,
            time.perf_counter() - inicio,
        )
        # Nada foi entregue: devolve o uso do limite diário.
        await _estornar_limite(user.id, comando_limite)
        try:
            await _enviar_texto(update, _mensagem_erro_operacao(exc), TECLADO_MENU)
        except Exception:
            logger.exception("Falha ao avisar o usuário sobre o erro do pedido.")
        return None, False
    finally:
        await _liberar_usuario(user.id)


def _texto_menu_inicial() -> str:
    return (
        f"Bem-vindo ao {NOME_BOT}!\n\n"
        "• Cronogramas prontos: escolha entre Completo e Foco (o que mais cai), de 15 dias a 11 meses\n"
        "• Simulado PDF: lotes de 10 (20–90) com confirmação\n"
        "• Questões PDF: padrão ENEM 2025\n"
        "• Resumo PDF: aprofundado + exemplos de perguntas\n"
        "• Proposta Redação: textos motivadores encorpados\n"
        "• Corrigir Redação: grade C1–C5 calibrada\n"
        "• Corrigir Questões: texto, imagem ou PDF + suas respostas\n"
        "• /cancelar — interrompe o fluxo atual\n"
        "• VIP Aprova 800+"
    )


def _limpar_dados_fluxo(context: ContextTypes.DEFAULT_TYPE) -> None:
    for chave in ("crono", "simulado", "questoes", "redacao", "correcao_questoes"):
        context.user_data.pop(chave, None)


async def _registrar_e_limpar_estado(update: Update) -> None:
    usuario = getattr(update, "effective_user", None)
    if not usuario:
        return

    def _trabalho() -> None:
        garantir_usuario(usuario.id, usuario.username, usuario.full_name)
        limpar_estado_simulado_lote(usuario.id)

    await _executar_db_seguro(_trabalho)


async def cmd_menu(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    await _registrar_e_limpar_estado(update)
    _limpar_dados_fluxo(context)
    await _enviar_texto(update, _texto_menu_inicial(), TECLADO_MENU)
    return AGUARDANDO_OPCAO_MENU


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    return await cmd_menu(update, context)


async def cmd_ajuda(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    # Como /ajuda também é fallback no meio de um fluxo, encerra o fluxo atual
    # em vez de deixar estado órfão para a próxima mensagem.
    await _registrar_e_limpar_estado(update)
    _limpar_dados_fluxo(context)
    await _enviar_texto(update, montar_mensagem_menu_rapido(), TECLADO_MENU)
    return AGUARDANDO_OPCAO_MENU


async def cancelar_fluxo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    _limpar_dados_fluxo(context)
    usuario = getattr(update, "effective_user", None)
    if usuario:
        await _executar_db_seguro(limpar_estado_simulado_lote, usuario.id)
    await _enviar_texto(update, "Fluxo cancelado. Use /menu para começar outro pedido.", TECLADO_MENU)
    return AGUARDANDO_OPCAO_MENU


async def iniciar_cronograma(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    context.user_data["crono"] = {}
    await _enviar_texto(
        update,
        "Escolha um cronograma pronto. “Foco” reúne os conteúdos que mais caem; “Completo” cobre o programa mais amplo.",
        TECLADO_CRONOGRAMAS_PRONTOS,
    )
    return CRONO_PERIODO


async def crono_receber_periodo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    if not update.message:
        return AGUARDANDO_OPCAO_MENU

    rotulo = " ".join((update.message.text or "").split())
    caminho_pdf = CATALOGO_CRONOGRAMAS_PRONTOS.get(rotulo.casefold())
    if caminho_pdf is None:
        await _enviar_texto(
            update,
            "Não reconheci essa opção. Escolha um dos cronogramas do teclado.",
            TECLADO_CRONOGRAMAS_PRONTOS,
        )
        return CRONO_PERIODO

    try:
        tamanho = caminho_pdf.stat().st_size if caminho_pdf.is_file() else -1
    except OSError:
        tamanho = -1
    if tamanho < 0 or tamanho > MAX_DOCUMENTO_TELEGRAM:
        logger.error(
            "PDF de cronograma indisponível ou grande demais: %s (%s bytes)",
            caminho_pdf,
            tamanho,
        )
        await _enviar_texto(
            update,
            "Esse cronograma está temporariamente indisponível. Avise a equipe para verificar os arquivos.",
            TECLADO_MENU,
        )
        return AGUARDANDO_OPCAO_MENU

    await _enviar_acao(update)
    chave_arquivo = rotulo.casefold()
    file_id = None
    try:
        file_id = await asyncio.to_thread(obter_id_documento_telegram, chave_arquivo)
    except Exception:
        logger.exception("Falha ao consultar o cache de cronogramas do Telegram.")

    if file_id:
        try:
            await update.message.reply_document(
                document=file_id,
                caption=_legenda(f"Cronograma pronto: {rotulo}."),
                reply_markup=TECLADO_MENU,
            )
            logger.info("Cronograma enviado pelo cache do Telegram: %s", rotulo)
            return AGUARDANDO_OPCAO_MENU
        except BadRequest as exc:
            logger.warning(
                "file_id de cronograma rejeitado pelo Telegram; reenviando o PDF local: "
                "%s detalhe=%s",
                rotulo,
                str(exc),
            )
            try:
                await asyncio.to_thread(remover_id_documento_telegram, chave_arquivo)
            except Exception:
                logger.exception("Falha ao remover file_id inválido do cronograma.")

    try:
        conteudo = await asyncio.to_thread(caminho_pdf.read_bytes)
        mensagem_enviada = await update.message.reply_document(
            document=InputFile(io.BytesIO(conteudo), filename=caminho_pdf.name),
            caption=_legenda(f"Cronograma pronto: {rotulo}."),
            reply_markup=TECLADO_MENU,
        )
        documento = getattr(mensagem_enviada, "document", None)
        novo_file_id = getattr(documento, "file_id", None)
        if isinstance(novo_file_id, str) and novo_file_id:
            try:
                await asyncio.to_thread(
                    salvar_id_documento_telegram,
                    chave_arquivo,
                    novo_file_id,
                )
            except Exception:
                logger.exception("Falha ao salvar file_id do cronograma: %s", rotulo)
    except Exception:
        logger.exception("Falha ao enviar cronograma: %s", caminho_pdf)
        await _enviar_texto(
            update,
            "Não consegui enviar esse cronograma agora. Tente novamente em instantes.",
            TECLADO_MENU,
        )
    return AGUARDANDO_OPCAO_MENU


def _nivel_reconhecido(texto: str | None) -> str | None:
    """Só aceita nível de verdade; qualquer outro texto não vira 'Misto'."""
    chave = _sem_acento(texto or "")
    if not re.search(r"\b(facil|medio|dificil|misto)\b", chave):
        return None
    return resolver_nivel_dificuldade(texto)


def _inteiro_cfg(valor: Any, padrao: int) -> int:
    if isinstance(valor, bool):
        return padrao
    try:
        return int(valor)
    except (TypeError, ValueError):
        return padrao


def _quantidade_entregue(resumo: str, padrao: int) -> int:
    parcial = re.search(r"\((\d+) de \d+(?: questões)?\)", str(resumo or ""))
    if not parcial:
        return padrao
    return max(1, min(padrao, int(parcial.group(1))))


async def iniciar_simulado(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    context.user_data["simulado"] = {}
    await _enviar_texto(update, "Qual área, matéria ou assunto você quer no simulado?", ReplyKeyboardMarkup([["Todas as áreas"], ["/menu"]], resize_keyboard=True))
    return SIMULADO_TEMA


async def simulado_receber_tema(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    tema = _texto_entrada(update)
    if not tema:
        await _enviar_texto(update, "Digite a área, matéria ou assunto do simulado.")
        return SIMULADO_TEMA
    context.user_data.setdefault("simulado", {})["tema"] = tema
    await _enviar_texto(
        update,
        f"Quantas questões? Digite qualquer número de {MIN_SIMULADO} a {MAX_SIMULADO}. "
        "Pedidos acima de 10 serão enviados em lotes de até 10, com confirmação entre os lotes.",
    )
    return SIMULADO_QTD


async def simulado_receber_qtd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    raw = (update.message.text or "").strip()
    quantidade = validar_quantidade_simulado(raw)
    if quantidade is None:
        await _enviar_texto(update, f"Digite qualquer número inteiro de {MIN_SIMULADO} a {MAX_SIMULADO}.")
        return SIMULADO_QTD
    context.user_data.setdefault("simulado", {})["qtd"] = quantidade
    await _enviar_texto(update, "Escolha o nível:", TECLADO_NIVEL)
    return SIMULADO_NIVEL


async def _enviar_lote_simulado(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    cfg = context.user_data.get("simulado") or {}
    tema = " ".join(str(cfg.get("tema") or "ENEM").split())[:300] or "ENEM"
    qtd = _inteiro_cfg(cfg.get("qtd"), 10)
    nivel = cfg.get("nivel") or "Misto (Fácil, Médio e Difícil)"
    proxima = _inteiro_cfg(cfg.get("proxima"), 1)
    if not (1 <= qtd <= MAX_SIMULADO) or not (1 <= proxima <= qtd):
        context.user_data.pop("simulado", None)
        await _enviar_texto(
            update,
            "Esse pedido expirou ou ficou inconsistente. Comece um novo simulado pelo menu.",
            TECLADO_MENU,
        )
        return AGUARDANDO_OPCAO_MENU
    usar_lotes_10 = qtd > TAMANHO_LOTE_SIMULADO

    if usar_lotes_10:
        fim = min(qtd, proxima + 9)
        qtd_envio = fim - proxima + 1
    else:
        fim, qtd_envio = qtd, qtd

    usuario = update.effective_user
    user_id = usuario.id if usuario else None
    nome_aluno = usuario.full_name if usuario else None

    if proxima == 1 and not await _validar_limite_pedido(
        update,
        "simulado",
        LIMITE_SIMULADOS_DIARIO,
        COOLDOWN_SIMULADO_SEGUNDOS,
    ):
        return AGUARDANDO_OPCAO_MENU

    cache_hit = await _questoes_estao_em_cache(
        update,
        user_id,
        tema,
        nivel,
        qtd_envio,
    )
    if cache_hit is None:
        if proxima == 1:
            await _estornar_limite(user_id, "simulado")
        return SIMULADO_LOTE_CONFIRMAR if usar_lotes_10 else AGUARDANDO_OPCAO_MENU
    await _enviar_acao(update)
    res, ok = await _executar_com_fila_sob_demanda(
        update,
        lambda: gerar_simulado_pdf(
            tema_ou_area=tema,
            qtd=qtd_envio,
            nome_aluno=nome_aluno,
            nivel_dificuldade=nivel,
            numero_inicial=proxima if usar_lotes_10 else 1,
            user_id=user_id,
        ),
        lotes=max(1, (qtd_envio + 9) // 10),
        tipo="simulado",
        payload={
            "tema": tema[:120],
            "quantidade": qtd_envio,
            "nivel": nivel,
            "lote_inicial": proxima,
        },
        cache_hit=cache_hit,
        comando_limite="simulado" if proxima == 1 else None,
    )
    if not ok or res is None:
        return SIMULADO_LOTE_CONFIRMAR if usar_lotes_10 else AGUARDANDO_OPCAO_MENU

    pdf_prova, pdf_gab, resumo_geracao = res
    quantidade_entregue = _quantidade_entregue(resumo_geracao, qtd_envio)
    fim_entregue = proxima + quantidade_entregue - 1
    slug = _limpar_nome_arquivo(tema)
    sufixo = f"{proxima}_{fim_entregue}" if usar_lotes_10 else f"{quantidade_entregue}q"
    documentos = [
        (pdf_prova, f"simulado_{slug}_{sufixo}.pdf", resumo_geracao, None),
        (
            pdf_gab,
            f"gabarito_{slug}_{sufixo}.pdf",
            f"Gabarito {sufixo}",
            TECLADO_PROXIMO_LOTE
            if (usar_lotes_10 and fim_entregue < qtd)
            else TECLADO_MENU,
        ),
    ]
    enviados = 0
    for buffer, nome_arquivo, legenda, teclado in documentos:
        try:
            await update.message.reply_document(
                document=InputFile(buffer, filename=nome_arquivo),
                caption=_legenda(legenda),
                reply_markup=teclado,
            )
            enviados += 1
        except Exception:
            logger.exception("Falha ao enviar documento do simulado: %s", nome_arquivo)
            break
    if enviados == 0:
        if proxima == 1:
            await _estornar_limite(user_id, "simulado")
        await _enviar_texto(
            update,
            "O simulado foi gerado, mas não consegui enviar o PDF. Tente novamente.",
            TECLADO_PROXIMO_LOTE if usar_lotes_10 else TECLADO_MENU,
        )
        return SIMULADO_LOTE_CONFIRMAR if usar_lotes_10 else AGUARDANDO_OPCAO_MENU
    if enviados < len(documentos):
        # A prova já foi entregue; avançar evita gerar outro lote com a mesma
        # numeração. O gabarito deste lote precisa ser pedido novamente.
        await _enviar_texto(
            update,
            "Enviei a prova, mas o gabarito falhou no envio. Avise a equipe se precisar dele.",
            TECLADO_PROXIMO_LOTE if (usar_lotes_10 and fim_entregue < qtd) else TECLADO_MENU,
        )

    if usar_lotes_10 and fim_entregue < qtd:
        cfg["proxima"] = fim_entregue + 1
        context.user_data["simulado"] = cfg
        if user_id is not None:
            await _executar_db_seguro(
                salvar_estado_simulado_lote,
                user_id,
                tema,
                qtd,
                nivel,
                fim_entregue + 1,
                True,
            )
        await _enviar_texto(
            update,
            f"Lote {proxima}–{fim_entregue} entregue. Responda: Quero o próximo lote.",
            TECLADO_PROXIMO_LOTE,
        )
        return SIMULADO_LOTE_CONFIRMAR

    context.user_data.pop("simulado", None)
    if user_id is not None:
        await _executar_db_seguro(limpar_estado_simulado_lote, user_id)
    return AGUARDANDO_OPCAO_MENU


async def simulado_receber_nivel_e_gerar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    nivel = _nivel_reconhecido(_texto_entrada(update, 80))
    if nivel is None:
        await _enviar_texto(update, "Escolha o nível no teclado: Fácil, Médio, Difícil ou Misto.", TECLADO_NIVEL)
        return SIMULADO_NIVEL
    cfg = context.user_data.get("simulado") or {}
    cfg["nivel"] = nivel
    cfg["proxima"] = 1
    context.user_data["simulado"] = cfg
    if _inteiro_cfg(cfg.get("qtd"), 10) == 0:
        context.user_data.pop("simulado", None)
        await _enviar_texto(
            update,
            "Quantidade aceita: 0. Não há questões a gerar; escolha um número de 1 a 90 para receber questões.",
            TECLADO_MENU,
        )
        return AGUARDANDO_OPCAO_MENU
    try:
        return await _enviar_lote_simulado(update, context)
    except (SimuladoError, AIServiceError) as exc:
        await _enviar_texto(update, _mensagem_erro_operacao(exc), TECLADO_MENU)
        return AGUARDANDO_OPCAO_MENU


async def simulado_confirmar_proximo_lote(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    resp = (update.message.text or "").strip().lower()
    if resp not in {"quero o próximo lote", "quero o proximo lote", "próximo lote", "proximo lote", "sim"}:
        await _enviar_texto(update, "Digite 'Quero o próximo lote' ou /menu para encerrar.", TECLADO_PROXIMO_LOTE)
        return SIMULADO_LOTE_CONFIRMAR
    try:
        return await _enviar_lote_simulado(update, context)
    except (SimuladoError, AIServiceError) as exc:
        await _enviar_texto(update, _mensagem_erro_operacao(exc), TECLADO_PROXIMO_LOTE)
        return SIMULADO_LOTE_CONFIRMAR


async def iniciar_questoes(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    context.user_data["questoes"] = {}
    await _enviar_texto(update, "Qual tema ou matéria você quer praticar?")
    return QUESTOES_TEMA


async def questoes_receber_tema(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    tema = _texto_entrada(update)
    if not tema:
        await _enviar_texto(update, "Digite o tema ou a matéria que você quer praticar.")
        return QUESTOES_TEMA
    context.user_data.setdefault("questoes", {})["tema"] = tema
    await _enviar_texto(update, f"Quantas questões? ({MIN_QUESTOES} a {MAX_QUESTOES}).")
    return QUESTOES_QTD


async def questoes_receber_qtd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    raw = _texto_entrada(update, 20)
    # isdigit() aceita "²"/"٣", que quebram int() ou viram outro número.
    if not re.fullmatch(r"[0-9]+", raw) or not (MIN_QUESTOES <= int(raw) <= MAX_QUESTOES):
        await _enviar_texto(update, f"Digite entre {MIN_QUESTOES} e {MAX_QUESTOES}.")
        return QUESTOES_QTD
    context.user_data.setdefault("questoes", {})["qtd"] = int(raw)
    await _enviar_texto(update, "Escolha o nível:", TECLADO_NIVEL)
    return QUESTOES_NIVEL


async def questoes_receber_nivel_e_gerar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    nivel = _nivel_reconhecido(_texto_entrada(update, 80))
    if nivel is None:
        await _enviar_texto(update, "Escolha o nível no teclado: Fácil, Médio, Difícil ou Misto.", TECLADO_NIVEL)
        return QUESTOES_NIVEL
    cfg = context.user_data.get("questoes") or {}
    tema = " ".join(str(cfg.get("tema") or "ENEM").split())[:300] or "ENEM"
    qtd = _inteiro_cfg(cfg.get("qtd"), 5)
    if not (MIN_QUESTOES <= qtd <= MAX_QUESTOES):
        context.user_data.pop("questoes", None)
        await _enviar_texto(update, "Esse pedido expirou. Comece novamente pelo menu.", TECLADO_MENU)
        return AGUARDANDO_OPCAO_MENU
    await _enviar_acao(update)
    usuario = update.effective_user
    user_id = usuario.id if usuario else None
    cache_hit = await _questoes_estao_em_cache(
        update,
        user_id,
        tema,
        nivel,
        qtd,
    )
    if cache_hit is None:
        return AGUARDANDO_OPCAO_MENU
    res, ok = await _executar_com_fila_sob_demanda(
        update,
        lambda: gerar_questoes_pdf(
            tema,
            qtd,
            nome_aluno=usuario.full_name if usuario else None,
            nivel_dificuldade=nivel,
            user_id=usuario.id if usuario else None,
        ),
        tipo="questões avulsas",
        payload={"tema": tema[:120], "quantidade": qtd, "nivel": nivel},
        cache_hit=cache_hit,
    )
    if ok and res is not None:
        pdf_buf, resumo_geracao = res
        entregue = _quantidade_entregue(resumo_geracao, qtd)
        try:
            await update.message.reply_document(
                document=InputFile(
                    pdf_buf,
                    filename=f"questoes_{_limpar_nome_arquivo(tema)}_{entregue}q.pdf",
                ),
                caption=_legenda(resumo_geracao),
                reply_markup=TECLADO_MENU,
            )
        except Exception:
            logger.exception("Falha ao enviar PDF de questões.")
            await _enviar_texto(
                update,
                "As questões foram geradas, mas não consegui enviar o PDF. Tente novamente.",
                TECLADO_MENU,
            )
    return AGUARDANDO_OPCAO_MENU


async def iniciar_resumo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    exemplos = "\n".join(f"• {p}" for p in EXEMPLOS_PERGUNTAS_RESUMO_PADRAO[:4])
    await _enviar_texto(update, f"Qual assunto você quer em PDF?\n\nExemplos:\n{exemplos}")
    return RESUMO_TEMA


async def resumo_receber_tema_e_gerar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    assunto = _texto_entrada(update)
    if not assunto:
        await _enviar_texto(update, "Digite o assunto do resumo.")
        return RESUMO_TEMA
    await _enviar_acao(update)
    chave_cache = f"{VERSAO_CACHE_RESUMO}:{assunto}"
    try:
        cache_hit = await asyncio.to_thread(buscar_resumo_cache, chave_cache)
    except Exception:
        logger.exception("Falha ao consultar cache de resumo | assunto=%s", assunto[:120])
        await _enviar_texto(update, "Não consegui consultar o cache de resumos. Tente novamente.")
        return AGUARDANDO_OPCAO_MENU
    dados, ok = await _executar_com_fila_sob_demanda(
        update,
        lambda: gerar_resumo_aprofundado_subtopicos(assunto),
        tipo="resumo",
        payload={"assunto": assunto[:160]},
        cache_hit=cache_hit is not None,
    )
    if ok and dados is not None:
        try:
            pdf_buf, _ = await asyncio.to_thread(
                montar_pdf_resumo_de_dados, dados, assunto
            )
        except Exception:
            logger.exception("Falha ao montar PDF do resumo | assunto=%s", assunto[:120])
            await _enviar_texto(
                update,
                "O resumo foi gerado, mas não consegui montar o PDF. Tente novamente.",
                TECLADO_MENU,
            )
            return AGUARDANDO_OPCAO_MENU
        perguntas_raw = dados.get("exemplos_perguntas") if isinstance(dados, dict) else []
        if isinstance(perguntas_raw, str):
            perguntas_raw = [perguntas_raw]
        elif not isinstance(perguntas_raw, list):
            perguntas_raw = []
        perguntas = [
            str(pergunta).strip()
            for pergunta in perguntas_raw
            if isinstance(pergunta, (str, int, float)) and str(pergunta).strip()
        ][:4]
        try:
            await update.message.reply_document(
                document=InputFile(pdf_buf, filename=f"resumo_{_limpar_nome_arquivo(assunto)}.pdf"),
                # Cortar depois do rodapé apagava o "/menu" da legenda.
                caption=_legenda(
                    f"Resumo: {assunto}\n\n" + "\n".join(f"• {p}" for p in perguntas)
                ),
                reply_markup=TECLADO_MENU,
            )
        except Exception:
            logger.exception("Falha ao enviar PDF do resumo.")
            await _enviar_texto(
                update,
                "O resumo foi gerado, mas não consegui enviar o PDF. Tente novamente.",
                TECLADO_MENU,
            )
    return AGUARDANDO_OPCAO_MENU


async def iniciar_proposta(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    await _enviar_texto(update, "Digite um tema ou o número do eixo:\n" + "\n".join(f"{k} — {v}" for k, v in EIXOS_REDACAO_OPCOES.items()))
    return PROPOSTA_TEMA


async def proposta_receber_tema_e_gerar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    entrada = _texto_entrada(update)
    if not entrada:
        await _enviar_texto(
            update,
            "Digite um tema ou o número do eixo:\n"
            + "\n".join(f"{k} — {v}" for k, v in EIXOS_REDACAO_OPCOES.items()),
        )
        return PROPOSTA_TEMA
    numero_eixo = re.fullmatch(r"([0-9]+)[\.\)]?", entrada)
    chave_eixo = numero_eixo.group(1) if numero_eixo else entrada
    eixo = EIXOS_REDACAO_OPCOES.get(chave_eixo)
    tema = None if eixo else entrada
    await _enviar_acao(update)
    res, ok = await _executar_com_fila_sob_demanda(
        update,
        lambda: gerar_proposta_redacao_pdf(tema, eixo),
        tipo="proposta de redação",
    )
    if ok and res is not None:
        pdf_buf, frase = res
        try:
            await update.message.reply_document(
                document=InputFile(
                    pdf_buf,
                    filename=f"proposta_{_limpar_nome_arquivo(frase)}.pdf",
                ),
                caption=_legenda(f"Proposta: {frase}"),
                reply_markup=TECLADO_MENU,
            )
        except Exception:
            logger.exception("Falha ao enviar PDF da proposta.")
            await _enviar_texto(
                update,
                "A proposta foi gerada, mas não consegui enviar o PDF. Tente novamente.",
                TECLADO_MENU,
            )
    return AGUARDANDO_OPCAO_MENU


async def iniciar_correcao_redacao(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    context.user_data["redacao"] = {}
    await _enviar_texto(update, "Informe qual é o tema da redação.")
    return REDACAO_TEMA


async def redacao_receber_tema(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    tema = _texto_entrada(update)
    if not tema:
        await _enviar_texto(update, "Informe qual é o tema da redação.")
        return REDACAO_TEMA
    context.user_data.setdefault("redacao", {})["tema"] = tema
    await _enviar_texto(update, f"Tema registrado: {tema}\nEnvie o texto, foto ou PDF.")
    return REDACAO_ENVIO


def _salvar_historico_correcao(update: Update, tema: str, dados: dict) -> None:
    usuario = getattr(update, "effective_user", None)
    if not usuario or not isinstance(dados, dict):
        return
    competencias_raw = dados.get("competencias")
    competencias = competencias_raw if isinstance(competencias_raw, list) else []
    por_codigo: dict[str, dict[str, Any]] = {}
    sem_codigo: list[dict[str, Any]] = []
    for item in competencias:
        if not isinstance(item, dict):
            continue
        codigo = str(item.get("codigo") or "").strip().upper()
        if codigo in {"C1", "C2", "C3", "C4", "C5"} and codigo not in por_codigo:
            por_codigo[codigo] = item
        elif not codigo:
            sem_codigo.append(item)
    # Competência fora de ordem ia para a coluna errada, e "160/200" virava 160200.
    notas: list[int] = []
    for codigo in ("C1", "C2", "C3", "C4", "C5"):
        item = por_codigo.get(codigo)
        if item is None and sem_codigo:
            item = sem_codigo.pop(0)
        notas.append(_nota_para_faixa_redacao(item.get("nota")) if item else 0)
    if por_codigo or any(notas):
        nota_total = sum(notas)
    else:
        encontrado = re.search(r"-?\d+", str(dados.get("nota_total") or ""))
        nota_total = (
            max(0, min(1000, int(encontrado.group(0)))) if encontrado else 0
        )
    registrar_correcao_redacao(
        usuario.id,
        tema or "Redação ENEM",
        nota_total,
        notas,
    )


async def _entregar_correcao_redacao(
    update: Update,
    tema: str,
    dados: dict[str, Any],
) -> int:
    usuario = getattr(update, "effective_user", None)
    user_id = getattr(usuario, "id", None)
    try:
        pdf_buf, resumo = await asyncio.to_thread(
            montar_pdf_correcao_redacao,
            dados,
            tema or "Redação ENEM",
        )
    except Exception:
        logger.exception("Falha ao montar PDF da correção de redação.")
        await _estornar_limite(user_id, "correcao_redacao")
        await _enviar_texto(
            update,
            "A correção foi gerada, mas não consegui montar o PDF. Envie a redação novamente.",
        )
        return REDACAO_ENVIO
    try:
        await update.message.reply_document(
            document=InputFile(
                pdf_buf,
                filename="correcao_redacao_aprova800.pdf",
            ),
            caption=_legenda(resumo),
            reply_markup=TECLADO_MENU,
        )
    except Exception:
        logger.exception("Falha ao enviar PDF da correção de redação.")
        await _estornar_limite(user_id, "correcao_redacao")
        await _enviar_texto(
            update,
            "A correção foi gerada, mas não consegui enviar o PDF. Envie a redação novamente.",
        )
        return REDACAO_ENVIO
    # Histórico só depois da entrega e sem poder derrubar o fluxo.
    await _executar_db_seguro(_salvar_historico_correcao, update, tema, dados)
    return AGUARDANDO_OPCAO_MENU


_MIME_POR_EXTENSAO = {
    ".pdf": "application/pdf",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


async def _baixar_midia_compativel(
    update: Update,
    estado_retorno: int,
    teclado: ReplyKeyboardMarkup | None = None,
) -> tuple[bytes, str] | None:
    """Valida formato e tamanho antes de baixar; devolve (bytes, mime)."""
    msg = getattr(update, "message", None)
    if msg is None:
        return None
    foto = getattr(msg, "photo", None)
    documento = getattr(msg, "document", None)
    if foto:
        maior = foto[-1]
        tamanho = getattr(maior, "file_size", None)
        if isinstance(tamanho, int) and tamanho > MAX_BYTES_MIDIA_GEMINI:
            await _enviar_texto(
                update,
                "Essa foto é grande demais. Envie uma imagem de até 15 MB.",
                teclado,
            )
            return None
        mime_type = "image/jpeg"
        origem = maior
    elif documento:
        mime_type = (getattr(documento, "mime_type", None) or "").split(";", 1)[0].strip().lower()
        if not mime_type:
            nome = str(getattr(documento, "file_name", None) or "").lower()
            mime_type = next(
                (
                    mime
                    for extensao, mime in _MIME_POR_EXTENSAO.items()
                    if nome.endswith(extensao)
                ),
                "",
            )
        if mime_type != "application/pdf" and not mime_type.startswith("image/"):
            await _enviar_texto(
                update,
                "Esse formato não é compatível. Envie foto ou PDF.",
                teclado,
            )
            return None
        tamanho = getattr(documento, "file_size", None)
        if isinstance(tamanho, int) and tamanho > MAX_BYTES_MIDIA_GEMINI:
            await _enviar_texto(
                update,
                "Esse arquivo é grande demais. Envie foto ou PDF de até 15 MB.",
                teclado,
            )
            return None
        origem = documento
    else:
        await _enviar_texto(update, "Envie o texto, uma foto ou um PDF.", teclado)
        return None
    try:
        arquivo = await origem.get_file()
        buffer = io.BytesIO()
        await arquivo.download_to_memory(out=buffer)
    except Exception:
        logger.exception("Falha ao baixar mídia enviada pelo usuário.")
        await _enviar_texto(
            update,
            "Não consegui baixar o arquivo enviado. Tente novamente.",
            teclado,
        )
        return None
    conteudo = buffer.getvalue()
    if not conteudo:
        await _enviar_texto(
            update,
            "O arquivo enviado está vazio. Tente novamente.",
            teclado,
        )
        return None
    if len(conteudo) > MAX_BYTES_MIDIA_GEMINI:
        await _enviar_texto(
            update,
            "Esse arquivo é grande demais. Envie foto ou PDF de até 15 MB.",
            teclado,
        )
        return None
    return conteudo, mime_type


async def redacao_receber_texto(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    texto = (update.message.text or "").strip()
    if len(texto) < 80:
        await _enviar_texto(update, "Envie o texto completo (ou foto/PDF).")
        return REDACAO_ENVIO
    if not await _validar_limite_pedido(
        update,
        "correcao_redacao",
        LIMITE_CORRECOES_REDACAO_DIARIO,
        COOLDOWN_CORRECAO_REDACAO_SEGUNDOS,
    ):
        return REDACAO_ENVIO
    tema = " ".join(
        str((context.user_data.get("redacao") or {}).get("tema") or "").split()
    )[:300]
    await _enviar_acao(update)
    dados, ok = await _executar_com_fila_sob_demanda(
        update,
        lambda: corrigir_redacao_estruturada_texto(texto, tema),
        tipo="correção de redação",
        payload={"tema": tema[:120], "caracteres": len(texto)},
        comando_limite="correcao_redacao",
    )
    if ok and dados is not None:
        return await _entregar_correcao_redacao(update, tema, dados)
    return REDACAO_ENVIO


async def redacao_receber_midia(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    msg = getattr(update, "message", None)
    if msg is None:
        return REDACAO_ENVIO
    tema = " ".join(
        str(
            (context.user_data.get("redacao") or {}).get("tema")
            or getattr(msg, "caption", None)
            or ""
        ).split()
    )[:300]
    baixado = await _baixar_midia_compativel(update, REDACAO_ENVIO)
    if baixado is None:
        return REDACAO_ENVIO
    dados_bytes, mime_type = baixado
    if not await _validar_limite_pedido(
        update,
        "correcao_redacao",
        LIMITE_CORRECOES_REDACAO_DIARIO,
        COOLDOWN_CORRECAO_REDACAO_SEGUNDOS,
    ):
        return REDACAO_ENVIO
    await _enviar_acao(update)
    dados, ok = await _executar_com_fila_sob_demanda(
        update,
        lambda: corrigir_redacao_estruturada_midia(dados_bytes, mime_type, tema),
        tipo="correção de redação por mídia",
        payload={
            "tema": tema[:120],
            "mime_type": mime_type,
            "bytes": len(dados_bytes),
        },
        comando_limite="correcao_redacao",
    )
    if ok and dados is not None:
        return await _entregar_correcao_redacao(update, tema, dados)
    return REDACAO_ENVIO


async def iniciar_correcao_questoes(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    context.user_data["correcao_questoes"] = {}
    await _enviar_texto(
        update,
        "Envie as questões e as respostas que você marcou no mesmo texto, PDF ou imagem. "
        "No texto, pode escrever, por exemplo: 1-A, 2-C. A correção explicada será enviada em PDF.",
        ReplyKeyboardMarkup([["/cancelar"], ["/menu"]], resize_keyboard=True),
    )
    return CORRECAO_QUESTOES_ENVIO


async def _processar_correcao_questoes(
    update: Update,
    gerar_dados: Callable[[], dict[str, Any]],
) -> int:
    await _enviar_acao(update)
    dados, ok = await _executar_com_fila_sob_demanda(
        update,
        gerar_dados,
        tipo="correção de questões",
    )
    if not ok or dados is None:
        return CORRECAO_QUESTOES_ENVIO
    try:
        pdf_buf, resumo = await asyncio.to_thread(
            montar_pdf_correcao_questoes, dados
        )
    except Exception:
        logger.exception("Os dados da correção não puderam ser usados para montar o PDF.")
        await _enviar_texto(update, MENSAGEM_SERVIDOR_OCUPADO, TECLADO_MENU)
        return CORRECAO_QUESTOES_ENVIO
    try:
        await update.message.reply_document(
            document=InputFile(pdf_buf, filename="correcao_questoes_aprova800.pdf"),
            caption=_legenda(resumo),
            reply_markup=TECLADO_MENU,
        )
    except Exception:
        logger.exception("Falha ao enviar PDF da correção de questões.")
        await _enviar_texto(
            update,
            "A correção foi gerada, mas não consegui enviar o PDF. Envie novamente.",
            ReplyKeyboardMarkup([["/cancelar"], ["/menu"]], resize_keyboard=True),
        )
        return CORRECAO_QUESTOES_ENVIO
    return AGUARDANDO_OPCAO_MENU


async def correcao_questoes_receber_texto(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> int:
    texto = (update.message.text or "").strip()
    if len(texto) < 30:
        await _enviar_texto(
            update,
            "Inclua os enunciados e suas respostas (ex.: 1-A, 2-C) no mesmo texto, PDF ou imagem.",
            ReplyKeyboardMarkup([["/cancelar"], ["/menu"]], resize_keyboard=True),
        )
        return CORRECAO_QUESTOES_ENVIO
    return await _processar_correcao_questoes(
        update,
        lambda: corrigir_questoes_estruturadas_texto(texto),
    )


async def correcao_questoes_receber_midia(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> int:
    msg = getattr(update, "message", None)
    if msg is None:
        return CORRECAO_QUESTOES_ENVIO
    baixado = await _baixar_midia_compativel(
        update,
        CORRECAO_QUESTOES_ENVIO,
        ReplyKeyboardMarkup([["/cancelar"], ["/menu"]], resize_keyboard=True),
    )
    if baixado is None:
        return CORRECAO_QUESTOES_ENVIO
    conteudo, mime_type = baixado
    legenda = " ".join(str(getattr(msg, "caption", None) or "").split())[:1000]
    return await _processar_correcao_questoes(
        update,
        lambda: corrigir_questoes_estruturadas_midia(conteudo, mime_type, legenda),
    )


async def enviar_vip(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    await _enviar_texto(update, MENSAGEM_VIP_APROVA800, TECLADO_MENU)
    return AGUARDANDO_OPCAO_MENU


async def rotear_opcao_menu(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    texto = _sem_acento(_texto_entrada(update, 200))
    if texto in ("menu", "/menu", "inicio"):
        return await cmd_menu(update, context)
    if texto in ("ajuda", "/ajuda"):
        return await cmd_ajuda(update, context)
    if "cronograma" in texto:
        return await iniciar_cronograma(update, context)
    # "corrigir questões" e "proposta de redação" precisam vir antes das
    # regras genéricas de questões/redação.
    if "corrigir" in texto and "quest" in texto:
        return await iniciar_correcao_questoes(update, context)
    if "proposta" in texto:
        return await iniciar_proposta(update, context)
    if "simulado" in texto:
        return await iniciar_simulado(update, context)
    if "quest" in texto:
        return await iniciar_questoes(update, context)
    if "resumo" in texto:
        return await iniciar_resumo(update, context)
    if "corrigir" in texto or "redacao" in texto:
        return await iniciar_correcao_redacao(update, context)
    if "vip" in texto:
        return await enviar_vip(update, context)
    await _enviar_texto(update, _texto_menu_inicial(), TECLADO_MENU)
    return AGUARDANDO_OPCAO_MENU


async def _monitorar_status_periodico() -> None:
    while True:
        logger.info(
            "Status do bot | pedidos=%s ativos=%s limite=%s concluídos=%s "
            "falhas_api=%s retries=%s usuários_processando=%s sobrecarga=%s",
            FILA_GEMINI.pendentes,
            FILA_GEMINI.ativas,
            FILA_GEMINI.max_concorrencia,
            FILA_GEMINI.concluidas,
            FILA_GEMINI.falhas,
            FILA_GEMINI.retries,
            len(USUARIOS_EM_PROCESSO),
            FILA_GEMINI.em_sobrecarga,
        )
        await asyncio.sleep(INTERVALO_STATUS_SEGUNDOS)


async def _iniciar_monitoramento(application: Application) -> None:
    await FILA_GEMINI.iniciar()
    application.bot_data["monitor_status"] = asyncio.create_task(
        _monitorar_status_periodico(),
        name="aprova800-status-periodico",
    )


async def _parar_monitoramento(application: Application) -> None:
    tarefa = application.bot_data.pop("monitor_status", None)
    try:
        if tarefa is not None and not tarefa.done():
            tarefa.cancel()
            try:
                await tarefa
            except asyncio.CancelledError:
                pass
    finally:
        await FILA_GEMINI.parar()


async def _tratar_erro_global(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.exception(
        "Erro não tratado em handler | update=%s",
        type(update).__name__,
        exc_info=context.error,
    )
    if isinstance(update, Update):
        try:
            await _enviar_texto(
                update,
                "Algo deu errado por aqui. Use /menu para começar novamente.",
                TECLADO_MENU,
            )
        except Exception:
            logger.exception("Falha ao avisar o usuário sobre erro não tratado.")


def main() -> None:
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN não configurada no .env.")
    init_db()
    request_options = {
        "read_timeout": 30,
        "write_timeout": 30,
        "connect_timeout": 15,
        "pool_timeout": 10,
    }
    app = (
        Application.builder()
        .token(token)
        .request(HTTPXRequest(**request_options))
        .get_updates_request(HTTPXRequest(**request_options))
        # Sem isto, um pedido longo de um usuário bloqueia todos os outros,
        # mesmo com a fila Gemini configurada para concorrência.
        .concurrent_updates(True)
        .post_init(_iniciar_monitoramento)
        .post_shutdown(_parar_monitoramento)
        .build()
    )
    conv = ConversationHandler(
        entry_points=[
            CommandHandler("cancelar", cancelar_fluxo),
            CommandHandler("start", cmd_start),
            CommandHandler("menu", cmd_menu),
            CommandHandler("ajuda", cmd_ajuda),
            CommandHandler("corrigir_questoes", iniciar_correcao_questoes),
            MessageHandler(filters.TEXT & ~filters.COMMAND, rotear_opcao_menu),
        ],
        states={
            AGUARDANDO_OPCAO_MENU: [MessageHandler(filters.TEXT & ~filters.COMMAND, rotear_opcao_menu)],
            CRONO_PERIODO: [MessageHandler(filters.TEXT & ~filters.COMMAND, crono_receber_periodo)],
            SIMULADO_TEMA: [MessageHandler(filters.TEXT & ~filters.COMMAND, simulado_receber_tema)],
            SIMULADO_QTD: [MessageHandler(filters.TEXT & ~filters.COMMAND, simulado_receber_qtd)],
            SIMULADO_NIVEL: [MessageHandler(filters.TEXT & ~filters.COMMAND, simulado_receber_nivel_e_gerar)],
            SIMULADO_LOTE_CONFIRMAR: [MessageHandler(filters.TEXT & ~filters.COMMAND, simulado_confirmar_proximo_lote)],
            QUESTOES_TEMA: [MessageHandler(filters.TEXT & ~filters.COMMAND, questoes_receber_tema)],
            QUESTOES_QTD: [MessageHandler(filters.TEXT & ~filters.COMMAND, questoes_receber_qtd)],
            QUESTOES_NIVEL: [MessageHandler(filters.TEXT & ~filters.COMMAND, questoes_receber_nivel_e_gerar)],
            RESUMO_TEMA: [MessageHandler(filters.TEXT & ~filters.COMMAND, resumo_receber_tema_e_gerar)],
            PROPOSTA_TEMA: [MessageHandler(filters.TEXT & ~filters.COMMAND, proposta_receber_tema_e_gerar)],
            REDACAO_TEMA: [MessageHandler(filters.TEXT & ~filters.COMMAND, redacao_receber_tema)],
            REDACAO_ENVIO: [
                MessageHandler(filters.PHOTO | filters.Document.ALL, redacao_receber_midia),
                MessageHandler(filters.TEXT & ~filters.COMMAND, redacao_receber_texto),
            ],
            CORRECAO_QUESTOES_ENVIO: [
                MessageHandler(filters.PHOTO | filters.Document.ALL, correcao_questoes_receber_midia),
                MessageHandler(filters.TEXT & ~filters.COMMAND, correcao_questoes_receber_texto),
            ],
        },
        fallbacks=[
            CommandHandler("cancelar", cancelar_fluxo),
            CommandHandler("menu", cmd_menu),
            CommandHandler("start", cmd_start),
            CommandHandler("ajuda", cmd_ajuda),
            CommandHandler("corrigir_questoes", iniciar_correcao_questoes),
        ],
        per_message=False,
    )
    app.add_handler(conv)
    app.add_error_handler(_tratar_erro_global)
    logger.info("%s iniciado.", NOME_BOT)
    app.run_polling(allowed_updates=Update.ALL_TYPES, bootstrap_retries=5)


if __name__ == "__main__":
    main()