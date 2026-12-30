from __future__ import annotations

import asyncio
import io
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from telegram import InputFile, ReplyKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, ContextTypes, ConversationHandler, MessageHandler, filters
from telegram.request import HTTPXRequest

from ai_service import (
    AIServiceError,
    EIXOS_REDACAO_OPCOES,
    EXEMPLOS_PERGUNTAS_RESUMO_PADRAO,
    FILA_GEMINI,
    categoria_gemini,
    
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
    gerar_resumo_aprofundado_subtopicos,
    montar_mensagem_menu_rapido,
)
from database import (
    buscar_resumo_cache,
    garantir_usuario,
    init_db,
    limpar_estado_simulado_lote,
    registrar_correcao_redacao,
    obter_nome_cadastro,
    registrar_uso_pesado,
    salvar_nome_cadastro,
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
LOCK_USUARIOS = asyncio.Lock()
INTERVALO_STATUS_SEGUNDOS = 10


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
    0,
    0,
)
# IDs do Telegram sem limite (dono/testes), separados por vírgula no .env:
# ADMIN_USER_IDS=123456789
ADMIN_USER_IDS = {
    int(parte) for parte in os.environ.get("ADMIN_USER_IDS", "").split(",")
    if parte.strip().isdigit()
}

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
    CADASTRO_NOME,
) = range(15)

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
    return (re.sub(r"[^a-zA-Z0-9_-]+", "_", (texto or "aprova800").strip())[:45] or "aprova800").strip("_")


async def _adquirir_usuario(user_id: int) -> bool:
    async with LOCK_USUARIOS:
        if user_id in USUARIOS_EM_PROCESSO:
            return False
        USUARIOS_EM_PROCESSO.add(user_id)
        return True


async def _liberar_usuario(user_id: int) -> None:
    async with LOCK_USUARIOS:
        USUARIOS_EM_PROCESSO.discard(user_id)


async def _enviar_texto(update: Update, texto: str, teclado: ReplyKeyboardMarkup | None = None) -> None:
    if update.message:
        await update.message.reply_text(anexar_menu_rodape(texto), reply_markup=teclado if teclado is not None else TECLADO_MENU)


def _mensagem_erro_operacao(erro: Exception) -> str:
    if isinstance(erro, (AIServiceError, SimuladoError)):
        detalhe = str(erro)
    else:
        detalhe = mensagem_erro_provedor(erro)
    return (
        f"{detalhe}\n\n"
        "🤖 Isso provavelmente foi um erro temporário da API de IA que gera "
        "o material. Já vai ser resolvido: espera um pouquinho e tenta de novo."
    )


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
    if user.id in ADMIN_USER_IDS:
        return True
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
            f"Você atingiu o limite de {limite_diario} simulados hoje. "
            "Esse limite existe para não sobrecarregar o servidor e não "
            "prejudicar os outros alunos que estão usando ao mesmo tempo. "
            f"Volta em {_formatar_tempo_espera(espera)} que libera de novo. "
            "As outras funções continuam liberadas."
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
):
    msg = update.message
    user = update.effective_user
    if not msg or not user:
        return None, False

    if not await _adquirir_usuario(user.id):
        await _enviar_texto(update, "⏳ Já estou finalizando seu pedido anterior. Não requisite nada nem envie novas mensagens enquanto isso.")
        return None, False

    async def _notificar_sobrecarga(posicao: int, eta_s: int) -> None:
        await msg.reply_text(
            anexar_menu_rodape(
                f"⏳ Pedido recebido! Posição na fila: {posicao}.\n"
                f"Tempo estimado: ~{_formatar_tempo_espera(eta_s)}.\n"
                + (
                    "Simulados e questões demoram mais porque a IA gera e "
                    "confere cada questão uma por uma, com alternativas e "
                    "gabarito. É esse processamento que causa a demora.\n"
                    if categoria_gemini(tipo) in {"simulado", "questoes"}
                    else "Esse tipo de pedido é mais leve e costuma voltar rápido.\n"
                )
                + "Não envie outro pedido enquanto este estiver sendo processado."
            )
        )

    inicio = time.perf_counter()
    logger.info(
        "Pedido iniciado | user_id=%s tipo=%s categoria=%s fila=%s",
        user.id,
        tipo,
        categoria_gemini(tipo),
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
    except Exception as exc:
        logger.exception(
            "Pedido falhou | user_id=%s tipo=%s duração=%.1fs",
            user.id,
            tipo,
            time.perf_counter() - inicio,
        )
        await _enviar_texto(update, _mensagem_erro_operacao(exc), TECLADO_MENU)
        return None, False
    finally:
        await _liberar_usuario(user.id)


def _texto_menu_inicial(nome_aluno: str | None = None) -> str:
    saudacao = f"Olá, {nome_aluno}! Bem-vindo ao {NOME_BOT}!" if nome_aluno else f"Bem-vindo ao {NOME_BOT}!"
    return (
        f"{saudacao}\n\n"
        "• Cronogramas prontos: escolha entre Completo e Foco (o que mais cai), de 15 dias a 11 meses\n"
        "• Simulado PDF: lotes de 10 (20–90) com confirmação\n"
        "• Questões PDF: padrão ENEM 2025\n"
        "• Resumo PDF: aprofundado + exemplos de perguntas\n"
        "• Proposta Redação: textos motivadores encorpados\n"
        "• Corrigir Redação: grade C1–C5 calibrada\n"
        "• Corrigir Questões: texto, imagem ou PDF + suas respostas\n"
        "• /cancelar — interrompe o fluxo atual\n"
        "• VIP Aprova 800+\n\n"
        "🤖 Os materiais são gerados com ajuda de IA. Se der algum erro, "
        "provavelmente é erro temporário da API e já vai ser resolvido: "
        "é só esperar um pouco e tentar de novo. Confira sempre o gabarito.\n"
        f"📝 Simulados: limite de {LIMITE_SIMULADOS_DIARIO} por dia, para não "
        "sobrecarregar o servidor e não prejudicar os outros alunos. "
        "As outras funções não têm esse limite."
    )


async def cmd_menu(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    nome_aluno = None
    if update.effective_user:
        garantir_usuario(update.effective_user.id, update.effective_user.username, update.effective_user.full_name)
        limpar_estado_simulado_lote(update.effective_user.id)
        nome_aluno = obter_nome_cadastro(update.effective_user.id)
    for k in ("crono", "simulado", "questoes", "redacao", "correcao_questoes"):
        context.user_data.pop(k, None)
    if not nome_aluno:
        await _enviar_texto(
            update,
            "Olá! Antes de começar, como você se chama? "
            "Manda só o seu nome, que eu guardo aqui e te chamo por ele.",
            ReplyKeyboardMarkup([["/menu"]], resize_keyboard=True),
        )
        return CADASTRO_NOME
    await _enviar_texto(update, _texto_menu_inicial(nome_aluno), TECLADO_MENU)
    return AGUARDANDO_OPCAO_MENU


async def cadastro_receber_nome(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    nome = " ".join(((update.message.text if update.message else "") or "").split())
    if not (2 <= len(nome) <= 80) or not any(c.isalpha() for c in nome):
        await _enviar_texto(update, "Manda só o seu nome, por favor. Exemplo: Maria Silva")
        return CADASTRO_NOME
    if update.effective_user:
        garantir_usuario(update.effective_user.id, update.effective_user.username, update.effective_user.full_name)
        salvar_nome_cadastro(update.effective_user.id, nome)
    await _enviar_texto(update, _texto_menu_inicial(nome), TECLADO_MENU)
    return AGUARDANDO_OPCAO_MENU


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    return await cmd_menu(update, context)


async def cmd_ajuda(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    await _enviar_texto(update, montar_mensagem_menu_rapido(), TECLADO_MENU)
    return AGUARDANDO_OPCAO_MENU


async def cancelar_fluxo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    for chave in ("crono", "simulado", "questoes", "redacao", "correcao_questoes"):
        context.user_data.pop(chave, None)
    if update.effective_user:
        limpar_estado_simulado_lote(update.effective_user.id)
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

    if not caminho_pdf.is_file():
        logger.error("PDF de cronograma não encontrado: %s", caminho_pdf)
        await _enviar_texto(
            update,
            "Esse cronograma está temporariamente indisponível. Avise a equipe para verificar os arquivos.",
            TECLADO_MENU,
        )
        return AGUARDANDO_OPCAO_MENU

    await update.message.chat.send_action(ChatAction.UPLOAD_DOCUMENT)
    with caminho_pdf.open("rb") as arquivo_pdf:
        await update.message.reply_document(
            document=InputFile(arquivo_pdf, filename=caminho_pdf.name),
            caption=anexar_menu_rodape(f"Cronograma pronto: {rotulo}."),
            reply_markup=TECLADO_MENU,
        )
    return AGUARDANDO_OPCAO_MENU


async def iniciar_simulado(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    context.user_data["simulado"] = {}
    await _enviar_texto(update, "Qual área, matéria ou assunto você quer no simulado?", ReplyKeyboardMarkup([["Todas as áreas"], ["/menu"]], resize_keyboard=True))
    return SIMULADO_TEMA


async def simulado_receber_tema(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    tema = (update.message.text or "").strip()
    if not tema:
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
    tema = cfg.get("tema") or "ENEM"
    qtd = int(cfg.get("qtd", 10))
    nivel = cfg.get("nivel") or "Misto (Fácil, Médio e Difícil)"
    proxima = int(cfg.get("proxima") or 1)
    usar_lotes_10 = qtd > TAMANHO_LOTE_SIMULADO

    if usar_lotes_10:
        fim = min(qtd, proxima + 9)
        qtd_envio = fim - proxima + 1
    else:
        fim, qtd_envio = qtd, qtd

    usuario = update.effective_user
    user_id = usuario.id if usuario else None
    nome_aluno = (obter_nome_cadastro(usuario.id) or usuario.full_name) if usuario else None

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
        return SIMULADO_LOTE_CONFIRMAR if usar_lotes_10 else AGUARDANDO_OPCAO_MENU
    await update.message.chat.send_action(ChatAction.UPLOAD_DOCUMENT)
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
    )
    if not ok or res is None:
        return SIMULADO_LOTE_CONFIRMAR if usar_lotes_10 else AGUARDANDO_OPCAO_MENU

    pdf_prova, pdf_gab, _ = res
    resumo_geracao = res[2]
    quantidade_entregue = qtd_envio
    parcial = re.search(r"\((\d+) de \d+ questões\)", resumo_geracao)
    if parcial:
        quantidade_entregue = int(parcial.group(1))
    fim_entregue = proxima + quantidade_entregue - 1
    slug = _limpar_nome_arquivo(tema)
    sufixo = f"{proxima}_{fim_entregue}" if usar_lotes_10 else f"{quantidade_entregue}q"
    await update.message.reply_document(
        document=InputFile(pdf_prova, filename=f"simulado_{slug}_{sufixo}.pdf"),
        caption=anexar_menu_rodape(resumo_geracao),
    )
    await update.message.reply_document(
        document=InputFile(pdf_gab, filename=f"gabarito_{slug}_{sufixo}.pdf"),
        caption=anexar_menu_rodape(f"Gabarito {sufixo}"),
        reply_markup=(
            TECLADO_PROXIMO_LOTE
            if (usar_lotes_10 and fim_entregue < qtd)
            else TECLADO_MENU
        ),
    )

    if usar_lotes_10 and fim_entregue < qtd:
        cfg["proxima"] = fim_entregue + 1
        context.user_data["simulado"] = cfg
        if user_id is not None:
            salvar_estado_simulado_lote(user_id, tema, qtd, nivel, fim_entregue + 1, True)
        await _enviar_texto(
            update,
            f"Lote {proxima}–{fim_entregue} entregue. Responda: Quero o próximo lote.",
            TECLADO_PROXIMO_LOTE,
        )
        return SIMULADO_LOTE_CONFIRMAR

    context.user_data.pop("simulado", None)
    if user_id is not None:
        limpar_estado_simulado_lote(user_id)
    return AGUARDANDO_OPCAO_MENU


async def simulado_receber_nivel_e_gerar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    cfg = context.user_data.get("simulado") or {}
    cfg["nivel"] = resolver_nivel_dificuldade(update.message.text)
    cfg["proxima"] = 1
    context.user_data["simulado"] = cfg
    if int(cfg.get("qtd", 10)) == 0:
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
    tema = (update.message.text or "").strip()
    if not tema:
        return QUESTOES_TEMA
    context.user_data.setdefault("questoes", {})["tema"] = tema
    await _enviar_texto(update, f"Quantas questões? ({MIN_QUESTOES} a {MAX_QUESTOES}).")
    return QUESTOES_QTD


async def questoes_receber_qtd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    raw = (update.message.text or "").strip()
    if not raw.isdigit() or not (MIN_QUESTOES <= int(raw) <= MAX_QUESTOES):
        await _enviar_texto(update, f"Digite entre {MIN_QUESTOES} e {MAX_QUESTOES}.")
        return QUESTOES_QTD
    context.user_data.setdefault("questoes", {})["qtd"] = int(raw)
    await _enviar_texto(update, "Escolha o nível:", TECLADO_NIVEL)
    return QUESTOES_NIVEL


async def questoes_receber_nivel_e_gerar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    cfg = context.user_data.get("questoes") or {}
    tema, qtd = cfg.get("tema") or "ENEM", int(cfg.get("qtd") or 5)
    nivel = resolver_nivel_dificuldade(update.message.text)
    await update.message.chat.send_action(ChatAction.UPLOAD_DOCUMENT)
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
        await update.message.reply_document(
            document=InputFile(
                pdf_buf,
                filename=f"questoes_{_limpar_nome_arquivo(tema)}_{qtd}q.pdf",
            ),
            caption=anexar_menu_rodape(resumo_geracao),
            reply_markup=TECLADO_MENU,
        )
    return AGUARDANDO_OPCAO_MENU


async def iniciar_resumo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    exemplos = "\n".join(f"• {p}" for p in EXEMPLOS_PERGUNTAS_RESUMO_PADRAO[:4])
    await _enviar_texto(update, f"Qual assunto você quer em PDF?\n\nExemplos:\n{exemplos}")
    return RESUMO_TEMA


async def resumo_receber_tema_e_gerar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    assunto = (update.message.text or "").strip()
    if not assunto:
        return RESUMO_TEMA
    await update.message.chat.send_action(ChatAction.UPLOAD_DOCUMENT)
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
        pdf_buf, _ = montar_pdf_resumo_de_dados(dados, assunto)
        perguntas = [str(p).strip() for p in (dados.get("exemplos_perguntas") or []) if str(p).strip()][:4]
        await update.message.reply_document(
            document=InputFile(pdf_buf, filename=f"resumo_{_limpar_nome_arquivo(assunto)}.pdf"),
            caption=anexar_menu_rodape(f"Resumo: {assunto}\n\n" + "\n".join(f"• {p}" for p in perguntas))[:1020],
            reply_markup=TECLADO_MENU,
        )
    return AGUARDANDO_OPCAO_MENU


async def iniciar_proposta(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    await _enviar_texto(update, "Digite um tema ou o número do eixo:\n" + "\n".join(f"{k} — {v}" for k, v in EIXOS_REDACAO_OPCOES.items()))
    return PROPOSTA_TEMA


async def proposta_receber_tema_e_gerar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    entrada = (update.message.text or "").strip()
    eixo = EIXOS_REDACAO_OPCOES.get(entrada)
    tema = None if eixo else entrada
    await update.message.chat.send_action(ChatAction.UPLOAD_DOCUMENT)
    res, ok = await _executar_com_fila_sob_demanda(
        update,
        lambda: gerar_proposta_redacao_pdf(tema, eixo),
        tipo="proposta de redação",
    )
    if ok and res is not None:
        pdf_buf, frase = res
        await update.message.reply_document(document=InputFile(pdf_buf, filename=f"proposta_{_limpar_nome_arquivo(frase)}.pdf"), caption=anexar_menu_rodape(f"Proposta: {frase}"), reply_markup=TECLADO_MENU)
    return AGUARDANDO_OPCAO_MENU


async def iniciar_correcao_redacao(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    context.user_data["redacao"] = {}
    await _enviar_texto(update, "Informe qual é o tema da redação.")
    return REDACAO_TEMA


async def redacao_receber_tema(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    tema = (update.message.text or "").strip()
    if not tema:
        return REDACAO_TEMA
    context.user_data.setdefault("redacao", {})["tema"] = tema
    await _enviar_texto(update, f"Tema registrado: {tema}\nEnvie o texto, foto ou PDF.")
    return REDACAO_ENVIO


def _salvar_historico_correcao(update: Update, tema: str, dados: dict) -> None:
    if not update.effective_user:
        return
    notas = [int(re.sub(r"\D", "", str(c.get("nota") or "0")) or "0") for c in (dados.get("competencias") or []) if isinstance(c, dict)]
    registrar_correcao_redacao(update.effective_user.id, tema or "Redação ENEM", int(dados.get("nota_total") or sum(notas)), notas)


async def redacao_receber_texto(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    texto = (update.message.text or "").strip()
    if len(texto) < 80:
        await _enviar_texto(update, "Envie o texto completo (ou foto/PDF).")
        return REDACAO_ENVIO
    tema = (context.user_data.get("redacao") or {}).get("tema") or ""
    await update.message.chat.send_action(ChatAction.UPLOAD_DOCUMENT)
    dados, ok = await _executar_com_fila_sob_demanda(
        update,
        lambda: corrigir_redacao_estruturada_texto(texto, tema),
        tipo="correção de redação",
        payload={"tema": tema[:120], "caracteres": len(texto)},
    )
    if ok and dados is not None:
        _salvar_historico_correcao(update, tema, dados)
        pdf_buf, resumo = montar_pdf_correcao_redacao(dados, tema or "Redação ENEM")
        await update.message.reply_document(document=InputFile(pdf_buf, filename="correcao_redacao_aprova800.pdf"), caption=anexar_menu_rodape(resumo[:900]), reply_markup=TECLADO_MENU)
    return AGUARDANDO_OPCAO_MENU


async def redacao_receber_midia(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    msg = update.message
    tema = (context.user_data.get("redacao") or {}).get("tema") or (msg.caption or "").strip()
    dados_bytes, mime_type = None, "image/jpeg"
    if msg.photo:
        buf = io.BytesIO()
        await (await msg.photo[-1].get_file()).download_to_memory(out=buf)
        dados_bytes = buf.getvalue()
    elif msg.document:
        buf = io.BytesIO()
        await (await msg.document.get_file()).download_to_memory(out=buf)
        dados_bytes, mime_type = buf.getvalue(), msg.document.mime_type or "application/pdf"
    if not dados_bytes:
        return REDACAO_ENVIO
    await update.message.chat.send_action(ChatAction.UPLOAD_DOCUMENT)
    dados, ok = await _executar_com_fila_sob_demanda(
        update,
        lambda: corrigir_redacao_estruturada_midia(dados_bytes, mime_type, tema),
        tipo="correção de redação por mídia",
        payload={
            "tema": tema[:120],
            "mime_type": mime_type,
            "bytes": len(dados_bytes),
        },
    )
    if ok and dados is not None:
        _salvar_historico_correcao(update, tema, dados)
        pdf_buf, resumo = montar_pdf_correcao_redacao(dados, tema or "Redação ENEM")
        await update.message.reply_document(document=InputFile(pdf_buf, filename="correcao_redacao_aprova800.pdf"), caption=anexar_menu_rodape(resumo[:900]), reply_markup=TECLADO_MENU)
    return AGUARDANDO_OPCAO_MENU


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
    await update.message.chat.send_action(ChatAction.UPLOAD_DOCUMENT)
    dados, ok = await _executar_com_fila_sob_demanda(
        update,
        gerar_dados,
        tipo="correção de questões",
    )
    if not ok or dados is None:
        return CORRECAO_QUESTOES_ENVIO
    try:
        pdf_buf, resumo = montar_pdf_correcao_questoes(dados)
    except SimuladoError:
        logger.exception("Os dados da correção não puderam ser usados para montar o PDF.")
        await _enviar_texto(update, MENSAGEM_SERVIDOR_OCUPADO, TECLADO_MENU)
        return AGUARDANDO_OPCAO_MENU
    await update.message.reply_document(
        document=InputFile(pdf_buf, filename="correcao_questoes_aprova800.pdf"),
        caption=anexar_menu_rodape(resumo[:900]),
        reply_markup=TECLADO_MENU,
    )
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
    msg = update.message
    if msg.photo:
        mime_type = "image/jpeg"
        arquivo = await msg.photo[-1].get_file()
    elif msg.document:
        mime_type = (msg.document.mime_type or "").split(";", 1)[0].lower()
        if mime_type != "application/pdf" and not mime_type.startswith("image/"):
            await _enviar_texto(
                update,
                "Esse formato não é compatível. Envie as questões e suas respostas em PDF ou imagem.",
                ReplyKeyboardMarkup([["/cancelar"], ["/menu"]], resize_keyboard=True),
            )
            return CORRECAO_QUESTOES_ENVIO
        arquivo = await msg.document.get_file()
    else:
        return CORRECAO_QUESTOES_ENVIO

    buffer = io.BytesIO()
    await arquivo.download_to_memory(out=buffer)
    conteudo = buffer.getvalue()
    if not conteudo:
        await _enviar_texto(update, "Não consegui ler o arquivo enviado. Tente novamente ou use /cancelar.")
        return CORRECAO_QUESTOES_ENVIO
    return await _processar_correcao_questoes(
        update,
        lambda: corrigir_questoes_estruturadas_midia(conteudo, mime_type, msg.caption or ""),
    )


async def enviar_vip(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    await _enviar_texto(update, MENSAGEM_VIP_APROVA800, TECLADO_MENU)
    return AGUARDANDO_OPCAO_MENU


async def rotear_opcao_menu(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    texto = (update.message.text or "").strip().lower()
    if texto in ("menu", "/menu", "inicio", "início"):
        return await cmd_menu(update, context)
    if "cronograma" in texto:
        return await iniciar_cronograma(update, context)
    if "simulado" in texto:
        return await iniciar_simulado(update, context)
    if "corrigir" in texto and "quest" in texto:
        return await iniciar_correcao_questoes(update, context)
    if "quest" in texto:
        return await iniciar_questoes(update, context)
    if "resumo" in texto:
        return await iniciar_resumo(update, context)
    if "proposta" in texto:
        return await iniciar_proposta(update, context)
    if "corrigir" in texto or "redaç" in texto or "redac" in texto:
        return await iniciar_correcao_redacao(update, context)
    if "vip" in texto:
        return await enviar_vip(update, context)
    await _enviar_texto(update, _texto_menu_inicial(obter_nome_cadastro(update.effective_user.id) if update.effective_user else None), TECLADO_MENU)
    return AGUARDANDO_OPCAO_MENU


async def _monitorar_status_periodico() -> None:
    while True:
        logger.info(
            "Status do bot | pedidos=%s ativos=%s limite=%s concluídos=%s "
            "falhas_api=%s retries=%s usuários_processando=%s sobrecarga=%s ativas_categoria=%s",
            FILA_GEMINI.pendentes,
            FILA_GEMINI.ativas,
            FILA_GEMINI.max_concorrencia,
            FILA_GEMINI.concluidas,
            FILA_GEMINI.falhas,
            FILA_GEMINI.retries,
            len(USUARIOS_EM_PROCESSO),
            FILA_GEMINI.em_sobrecarga,
            FILA_GEMINI.ativas_por_categoria,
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
    if tarefa is not None and not tarefa.done():
        tarefa.cancel()
        try:
            await tarefa
        except asyncio.CancelledError:
            pass
    await FILA_GEMINI.parar()


def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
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
            CADASTRO_NOME: [MessageHandler(filters.TEXT & ~filters.COMMAND, cadastro_receber_nome)],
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
        ],
        per_message=False,
    )
    app.add_handler(conv)
    logger.info("%s iniciado.", NOME_BOT)
    app.run_polling(allowed_updates=Update.ALL_TYPES, bootstrap_retries=5)


if __name__ == "__main__":
    main()
