from __future__ import annotations
import datetime
import hashlib
import io
import json
import logging
import os
import random
import re
import threading
import time
import unicodedata
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import simpleSplit
from reportlab.platypus import HRFlowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ai_service import (
    ErroProvedorAI,
    EXEMPLOS_PERGUNTAS_RESUMO_PADRAO,
    MODELOS_FALLBACK,
    NOME_BOT,
    REFERENCIA_ENEM_2025,
    _nota_para_faixa_redacao,
    _sanear_json_string,
    _validar_proposta_redacao,
    codigo_erro_provedor,
    erro_provedor_repetivel,
    gerar_proposta_redacao_com_dados_reais,
    gerar_resumo_aprofundado_subtopicos,
    obter_modelos_disponiveis,
)

load_dotenv()

logger = logging.getLogger(__name__)

MODEL_ID = "gemini-3.5-flash-lite"
MIN_QUESTOES = 1
MAX_QUESTOES = 10
MIN_SIMULADO = 0
MAX_SIMULADO = 90
TAMANHO_LOTE_SIMULADO = 10
MARGEM_SEGURANCA_QUESTOES = 1
MAX_QUESTOES_POR_REQUISICAO = TAMANHO_LOTE_SIMULADO + MARGEM_SEGURANCA_QUESTOES
MAX_TOKENS_RESPOSTA_QUESTOES = 16384
MIN_TEXTO_APOIO_CARACTERES = 550
MAX_TEXTO_APOIO_CARACTERES = 1000
MIN_PALAVRAS_DISTINTAS_TEXTO_APOIO = 14
MAX_LINHAS_TEXTO_APOIO = 20

SCHEMA_RESPOSTA_QUESTOES = {
    "type": "OBJECT",
    "properties": {
        "questoes": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "numero": {"type": "INTEGER"},
                    "disciplina": {"type": "STRING"},
                    "assunto": {"type": "STRING"},
                    "habilidade": {"type": "STRING"},
                    "raciocinio_central": {"type": "STRING"},
                    "incidencia_pct": {"type": "STRING"},
                    "nivel": {
                        "type": "STRING",
                        "enum": ["Fácil", "Médio", "Difícil"],
                    },
                    "texto_apoio": {"type": "STRING"},
                    "comando": {"type": "STRING"},
                    "alternativas": {
                        "type": "OBJECT",
                        "properties": {
                            letra: {"type": "STRING"}
                            for letra in ("A", "B", "C", "D", "E")
                        },
                        "required": ["A", "B", "C", "D", "E"],
                    },
                    "gabarito": {
                        "type": "STRING",
                        "enum": ["A", "B", "C", "D", "E"],
                    },
                    "comentario": {"type": "STRING"},
                },
                "required": [
                    "numero",
                    "disciplina",
                    "assunto",
                    "habilidade",
                    "raciocinio_central",
                    "incidencia_pct",
                    "nivel",
                    "texto_apoio",
                    "comando",
                    "alternativas",
                    "gabarito",
                    "comentario",
                ],
            },
        }
    },
    "required": ["questoes"],
}

MARCA_DAGUA_TEXTO = "APROVA 800+"
COR_MARCA_DAGUA_SUAVE = colors.Color(0.08, 0.16, 0.31, alpha=0.07)
COR_MARCA_DAGUA_CANTO = colors.Color(0.08, 0.16, 0.31, alpha=0.55)
COR_CAPA_FUNDO = colors.HexColor("#0B1B37")
COR_CAPA_LARANJA = colors.HexColor("#FF6B0B")
COR_CAPA_AMARELA = colors.HexColor("#FFD21F")
COR_CAPA_CIANO = colors.HexColor("#35BCEB")

NIVEIS_VALIDOS = {
    "1": "Fácil", "2": "Médio", "3": "Difícil", "4": "Misto (Fácil, Médio e Difícil)",
    "facil": "Fácil", "fácil": "Fácil", "medio": "Médio", "médio": "Médio",
    "dificil": "Difícil", "difícil": "Difícil", "misto": "Misto (Fácil, Médio e Difícil)",
}


class SimuladoError(Exception):
    """Erro de validação ou geração de PDF."""


def resolver_nivel_dificuldade(entrada: str | None) -> str:
    chave = (entrada or "").strip().lower()
    if chave in NIVEIS_VALIDOS:
        return NIVEIS_VALIDOS[chave]
    if "fac" in chave or "fác" in chave:
        return "Fácil"
    if "dif" in chave:
        return "Difícil"
    if "med" in chave or "méd" in chave:
        return "Médio"
    return "Misto (Fácil, Médio e Difícil)"


def validar_quantidade_simulado(entrada: str) -> int | None:
    texto = (entrada or "").strip()
    # isdigit() aceita "²"/"٣", que quebram int() ou viram outro número.
    if not re.fullmatch(r"[0-9]+", texto):
        return None
    quantidade = int(texto)
    return quantidade if MIN_SIMULADO <= quantidade <= MAX_SIMULADO else None


_CLIENTE_GENAI: genai.Client | None = None
_LOCK_CLIENTE_GENAI = threading.Lock()


def _obter_cliente_genai() -> genai.Client:
    # Um cliente por lote vazava conexões; reutiliza o mesmo (thread-safe).
    global _CLIENTE_GENAI
    if _CLIENTE_GENAI is not None:
        return _CLIENTE_GENAI
    with _LOCK_CLIENTE_GENAI:
        if _CLIENTE_GENAI is None:
            api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
            if not api_key:
                raise SimuladoError("GEMINI_API_KEY não encontrada no ambiente ou arquivo .env.")
            _CLIENTE_GENAI = genai.Client(api_key=api_key)
    return _CLIENTE_GENAI


def _extrair_json(texto: str) -> dict[str, Any]:
    limpo = (texto or "").strip()
    if not limpo:
        raise SimuladoError("O Gemini retornou uma resposta vazia para as questões.")
    try:
        dados = json.loads(_sanear_json_string(limpo))
    except json.JSONDecodeError as exc:
        raise SimuladoError(
            f"O Gemini retornou JSON inválido (linha {exc.lineno}, coluna {exc.colno})."
        ) from exc
    if not isinstance(dados, dict) or not isinstance(dados.get("questoes"), list):
        raise SimuladoError("Estrutura JSON inválida: chave 'questoes' ausente.")
    return dados


def _config_geracao_questoes() -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        temperature=0.65,
        response_mime_type="application/json",
        response_schema=SCHEMA_RESPOSTA_QUESTOES,
        max_output_tokens=MAX_TOKENS_RESPOSTA_QUESTOES,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def _cota_misto_para_lote(qtd_lote: int) -> list[str]:
    if qtd_lote < 1:
        return []
    pesos = (("Difícil", 0.40), ("Médio", 0.30), ("Fácil", 0.30))
    quantidades = [int(qtd_lote * peso) for _, peso in pesos]
    sobras = qtd_lote - sum(quantidades)
    ordem_restos = sorted(
        range(len(pesos)),
        key=lambda indice: (-(qtd_lote * pesos[indice][1] - quantidades[indice]), indice),
    )
    for indice in ordem_restos[:sobras]:
        quantidades[indice] += 1
    cotas = [
        nivel
        for (nivel, _), quantidade in zip(pesos, quantidades)
        for _ in range(quantidade)
    ]
    random.shuffle(cotas)
    return cotas


def _assinatura_texto(texto: str) -> str:
    normalizado = unicodedata.normalize("NFKD", texto.casefold())
    sem_acento = "".join(char for char in normalizado if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", sem_acento).strip()


def _hash_questao(questao: dict[str, Any]) -> str:
    alternativas = _normalizar_alternativas(questao.get("alternativas"))
    conteudo_canonico = {
        "texto_apoio": _assinatura_texto(str(questao.get("texto_apoio") or "")),
        "comando": _assinatura_texto(str(questao.get("comando") or "")),
        "alternativas": sorted(
            _assinatura_texto(alternativas[letra])
            for letra in ("A", "B", "C", "D", "E")
        ),
    }
    serializado = json.dumps(
        conteudo_canonico,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serializado.encode("utf-8")).hexdigest()


def _normalizar_questao(
    questao: dict[str, Any],
    numero: int,
    nivel: str,
) -> dict[str, Any]:
    apoio = " ".join(str(questao.get("texto_apoio") or "").split())
    comando = " ".join(str(questao.get("comando") or "").split())
    alternativas = _normalizar_alternativas(questao.get("alternativas"))
    gabarito = str(questao.get("gabarito") or "").strip().upper()
    comentario = " ".join(str(questao.get("comentario") or "").split())
    palavras_contexto = re.findall(r"\b[\wÀ-ÿ]{2,}\b", apoio.casefold())
    linhas_contexto = simpleSplit(
        apoio,
        "Helvetica",
        10,
        A4[0] - 3.6 * cm,
    )
    if (
        len(apoio) < MIN_TEXTO_APOIO_CARACTERES
        or len(set(palavras_contexto)) < MIN_PALAVRAS_DISTINTAS_TEXTO_APOIO
    ):
        raise SimuladoError(
            f"A questão {numero} não tem contexto suficiente: o texto-base precisa ter "
            f"ao menos {MIN_TEXTO_APOIO_CARACTERES} caracteres e "
            f"{MIN_PALAVRAS_DISTINTAS_TEXTO_APOIO} palavras distintas."
        )
    if len(apoio) > MAX_TEXTO_APOIO_CARACTERES:
        raise SimuladoError(
            f"O texto-base da questão {numero} ultrapassa "
            f"{MAX_TEXTO_APOIO_CARACTERES} caracteres."
        )
    if len(linhas_contexto) > MAX_LINHAS_TEXTO_APOIO:
        raise SimuladoError(
            f"O texto-base da questão {numero} ultrapassa {MAX_LINHAS_TEXTO_APOIO} linhas no PDF."
        )
    if len(comando) < 12:
        raise SimuladoError(f"A questão {numero} veio sem um comando de resposta claro.")
    if any(not alternativas[letra].strip() for letra in ("A", "B", "C", "D", "E")):
        raise SimuladoError(f"A questão {numero} não contém cinco alternativas completas.")
    assinaturas_alternativas = {_assinatura_texto(valor) for valor in alternativas.values()}
    if len(assinaturas_alternativas) != 5:
        raise SimuladoError(f"A questão {numero} contém alternativas repetidas.")
    if gabarito not in {"A", "B", "C", "D", "E"}:
        raise SimuladoError(f"A questão {numero} não tem gabarito válido.")
    habilidade = " ".join(str(questao.get("habilidade") or "").split())
    raciocinio = " ".join(str(questao.get("raciocinio_central") or "").split())
    if len(habilidade) < 20:
        raise SimuladoError(f"A questão {numero} não identifica a habilidade avaliada.")
    if len(raciocinio) < 40:
        raise SimuladoError(f"A questão {numero} não descreve o raciocínio exigido.")
    if len(comentario) < 100:
        raise SimuladoError(f"A resolução comentada da questão {numero} está incompleta.")
    return {
        "numero": numero,
        "disciplina": str(questao.get("disciplina") or "Geral").strip()[:120],
        "assunto": str(questao.get("assunto") or "Conteúdo ENEM").strip()[:200],
        "habilidade": habilidade,
        "raciocinio_central": raciocinio,
        "incidencia_pct": _normalizar_incidencia(questao.get("incidencia_pct")),
        "nivel": nivel,
        "texto_apoio": apoio,
        "comando": comando,
        "alternativas": alternativas,
        "gabarito": gabarito,
        "comentario": comentario,
    }


def _normalizar_incidencia(inc_raw: Any) -> str:
    txt = str(inc_raw or "").strip()
    if not txt:
        return "Não estimada"
    if "%" not in txt:
        nums = re.findall(r"\d+(?:[.,]\d+)?", txt)
        if nums:
            return f"{nums[0]}% de incidência"
    return txt[:32]


def _desenhar_marca_dagua_em_todos_pdfs(canvas, doc):
    canvas.saveState()
    largura, altura = A4
    canvas.setFillColor(COR_MARCA_DAGUA_SUAVE)
    canvas.setFont("Helvetica-Bold", 46)
    canvas.translate(largura / 2.0, altura / 2.0)
    canvas.rotate(32)
    for y in (-140, 0, 140):
        canvas.drawCentredString(0, y, MARCA_DAGUA_TEXTO)
    canvas.restoreState()

    canvas.saveState()
    canvas.setStrokeColor(COR_CAPA_AMARELA)
    canvas.setLineWidth(2)
    canvas.line(1.2 * cm, altura - 1.25 * cm, largura - 1.2 * cm, altura - 1.25 * cm)
    canvas.setFillColor(COR_MARCA_DAGUA_CANTO)
    canvas.setFont("Helvetica-Bold", 8.5)
    canvas.drawString(1.2 * cm, altura - 1.0 * cm, MARCA_DAGUA_TEXTO)
    canvas.drawRightString(largura - 1.2 * cm, 0.9 * cm, MARCA_DAGUA_TEXTO)
    canvas.restoreState()


def _normalizar_alternativas(raw_alts: Any) -> dict[str, str]:
    letras = ["A", "B", "C", "D", "E"]
    out: dict[str, str] = {}
    def _limpar(letra: str, valor: Any) -> str:
        # Só remove o prefixo se for a própria letra ("B) ..."). Com ponto,
        # exige maiúscula/dígito depois: "E. coli" é conteúdo, não prefixo.
        return re.sub(
            rf"^{letra}(?:[\)\-:]\s*|\.\s+(?![a-zà-öø-ÿ]))",
            "",
            str("" if valor is None else valor).strip(),
            flags=re.IGNORECASE,
        )

    if isinstance(raw_alts, dict):
        for l in letras:
            v = raw_alts.get(l)
            if v is None:
                v = raw_alts.get(l.lower())
            out[l] = _limpar(l, v)
        return out
    for i, l in enumerate(letras):
        v = raw_alts[i] if isinstance(raw_alts, list) and i < len(raw_alts) else ""
        out[l] = _limpar(l, v)
    return out


def _solicitar_lote_questoes_ia(
    area_ou_tema: str,
    qtd_lote: int,
    numero_inicial: int,
    nivel_dificuldade: str,
    contextos_anteriores: list[str] | None = None,
) -> list[dict[str, Any]]:
    client = _obter_cliente_genai()
    nivel_resolvido = resolver_nivel_dificuldade(nivel_dificuldade)
    cotas = [nivel_resolvido] * qtd_lote if nivel_resolvido in ("Fácil", "Médio", "Difícil") else _cota_misto_para_lote(qtd_lote)
    contextos = (contextos_anteriores or [])[-20:]
    prompt_base = f"""
Crie exatamente {qtd_lote} questões originais de múltipla escolha inspiradas nas competências do ENEM,
para o tema "{area_ou_tema}". Use como referência de estilo, não como fonte de questões copiadas:
{REFERENCIA_ENEM_2025}
Numere de {numero_inicial} a {numero_inicial + qtd_lote - 1}, em ordem contínua.
Níveis obrigatórios por posição: {json.dumps(cotas, ensure_ascii=False)}.
Contextos já usados neste pedido que não podem ser repetidos nem parafraseados:
{json.dumps(contextos, ensure_ascii=False)}
Cada questão deve avaliar uma habilidade/conteúdo diferente e claramente identificável. Escreva um texto-base
contextualizado e substancial, com 550 a 1000 caracteres (nunca menos de 550 nem mais de 1000),
necessário para resolver a questão. Use 4 a 7 frases com informações concretas: dados e condições em exatas;
trecho argumentativo, situação histórica/social, relato de pesquisa, política pública ou cenário cotidiano
verossímil nas demais áreas. Dê ao estudante elementos para interpretar, comparar ou inferir; não reduza o
contexto a uma frase decorativa nem repita o comando em outras palavras. O contexto deve sustentar a questão,
mas não entregar a resposta explicitamente. Evite enchimento e mantenha o texto-base em até 20 linhas no A4.
Em exatas, inclua os dados, grandezas, unidades e condições necessários para resolver, sem omitir informações
que tornem o problema indeterminado. O comando deve se apoiar diretamente no texto e cobrar interpretação
ou aplicação, não uma definição que poderia ser respondida sem lê-lo.
Questões fáceis devem avaliar aplicação direta de um conceito; médias devem combinar interpretação e
aplicação; difíceis devem exigir transferência do conceito e pelo menos três etapas de raciocínio.
Não reutilize contexto, números, personagens, situação, comando ou raciocínio entre questões. Evite aberturas
repetitivas como "Em uma escola...", "Considere que..." e "Em uma comunidade..."; varie o gênero e o ponto
de partida de cada texto-base.
Não invente gráficos ou imagens que não estejam descritos no texto.
As cinco alternativas devem ser plausíveis, distintas, paralelas em forma e mutuamente exclusivas, com
apenas uma resposta inequivocamente correta. Alternativas numéricas e expressões podem ser curtas. Cada
distrator deve representar um erro conceitual específico, como troca de grandeza, inversão de unidade,
leitura literal ou confusão entre causa e consequência; não use respostas absurdas. O comentário deve
mostrar as etapas do raciocínio, justificar a correta e apontar o erro provável nos principais distratores.
Inclua habilidade (o que o estudante precisa demonstrar) e raciocinio_central (etapas para chegar à resposta).
Não invente estatísticas ou atribua dados a fontes sem base. Se não houver dado validado, escreva
"Não estimada" no campo de incidência.
Retorne JSON estritamente válido, sem markdown. Não use comandos LaTeX ou barras invertidas nos textos;
escreva fórmulas com notação simples ou Unicode. Se uma barra invertida literal for indispensável numa
string JSON, escape-a corretamente.
Retorne exatamente {qtd_lote} objetos na lista. Responda somente JSON válido com a chave "questoes",
contendo exatamente os campos numero, disciplina,
assunto, habilidade, raciocinio_central, incidencia_pct, nivel, texto_apoio, comando, alternativas
(objeto A..E), gabarito e comentario.
"""
    modelos = list(
        dict.fromkeys(obter_modelos_disponiveis(client) or MODELOS_FALLBACK or [MODEL_ID])
    )[:2]
    ultimo_erro: Exception | None = None
    ultima_resposta_invalida: Exception | None = None
    for indice_modelo, modelo in enumerate(modelos):
        prompt = prompt_base
        respostas_invalidas = 0
        tentativas_modelo = 2 if indice_modelo == 0 else 1
        for _ in range(tentativas_modelo):
            inicio = time.perf_counter()
            try:
                resposta = client.models.generate_content(
                    model=modelo,
                    contents=prompt,
                    config=_config_geracao_questoes(),
                )
            except Exception as exc:
                ultimo_erro = exc
                logger.warning(
                    "Falha ao gerar questões: modelo=%s codigo_http=%s tipo=%s "
                    "latência=%.2fs detalhe=%s",
                    modelo,
                    codigo_erro_provedor(exc),
                    type(exc).__name__,
                    time.perf_counter() - inicio,
                    str(exc)[:400],
                )
                if codigo_erro_provedor(exc) == 404 or erro_provedor_repetivel(exc):
                    break
                raise ErroProvedorAI(exc) from exc
            ultimo_erro = None
            logger.info(
                "Resposta de questões recebida | modelo=%s latência=%.2fs",
                modelo,
                time.perf_counter() - inicio,
            )
            try:
                bruto = _extrair_json(resposta.text or "").get("questoes") or []
                if len(bruto) != qtd_lote or not all(isinstance(item, dict) for item in bruto):
                    raise SimuladoError(f"A resposta precisa conter exatamente {qtd_lote} questões.")
                itens = [
                    _normalizar_questao(
                        item,
                        numero_inicial + indice,
                        nivel_resolvido if nivel_resolvido in {"Fácil", "Médio", "Difícil"} else cotas[indice],
                    )
                    for indice, item in enumerate(bruto)
                ]
                assinaturas_lote: set[str] = set()
                anteriores = {_assinatura_texto(texto) for texto in contextos}
                for item in itens:
                    assinatura = _assinatura_texto(f"{item['texto_apoio']} {item['comando']}")
                    repetiu_anterior = any(
                        assinatura == outra
                        or (
                            min(len(assinatura), len(outra)) >= 80
                            and (assinatura in outra or outra in assinatura)
                        )
                        for outra in anteriores
                    )
                    repetiu_no_lote = any(
                        assinatura == outra
                        or (
                            min(len(assinatura), len(outra)) >= 80
                            and (assinatura in outra or outra in assinatura)
                        )
                        for outra in assinaturas_lote
                    )
                    if repetiu_anterior or repetiu_no_lote:
                        raise SimuladoError("A resposta repetiu o contexto de outra questão.")
                    assinaturas_lote.add(assinatura)
                return itens
            except (json.JSONDecodeError, SimuladoError, TypeError, ValueError) as exc:
                respostas_invalidas += 1
                ultima_resposta_invalida = exc
                logger.warning(
                    "Resposta de questões inválida: modelo=%s tentativa=%s tipo=%s detalhe=%s",
                    modelo,
                    respostas_invalidas,
                    type(exc).__name__,
                    str(exc)[:400],
                )
                if respostas_invalidas >= 2:
                    break
                if isinstance(exc, json.JSONDecodeError):
                    detalhe_validacao = (
                        f"O JSON anterior está inválido na linha {exc.lineno}, coluna {exc.colno}. "
                        "Escape barras invertidas dentro de strings como \\\\ e não use markdown."
                    )
                else:
                    detalhe_validacao = f"A resposta anterior falhou na validação: {exc}."
                prompt = (
                    f"{prompt_base}\n"
                    f"{detalhe_validacao} Gere novamente todos os itens, corrigindo o problema "
                    "e mantendo a quantidade exata."
                )
    if ultimo_erro is not None:
        raise ErroProvedorAI(ultimo_erro) from ultimo_erro
    if ultima_resposta_invalida is not None:
        raise SimuladoError(
            "O Gemini devolveu questões inválidas após uma tentativa de correção por modelo. "
            "Confira os detalhes registrados no log; nenhum erro foi classificado como sobrecarga."
        ) from ultima_resposta_invalida
    raise SimuladoError("Nenhum modelo Gemini foi disponibilizado para gerar as questões.")


def _nivel_questao_cache(questao: dict[str, Any], nivel_solicitado: str) -> str:
    if nivel_solicitado in {"Fácil", "Médio", "Difícil"}:
        return nivel_solicitado
    nivel_cache = str(questao.get("nivel") or "Médio").strip()
    return nivel_cache if nivel_cache in {"Fácil", "Médio", "Difícil"} else "Médio"


def questoes_compartilhadas_disponiveis(
    user_id: int | None,
    area_ou_tema: str,
    nivel_dificuldade: str,
    quantidade: int,
) -> bool:
    if (
        not isinstance(user_id, int)
        or isinstance(user_id, bool)
        or user_id <= 0
        or isinstance(quantidade, bool)
        or quantidade <= 0
    ):
        return False
    import database

    nivel = resolver_nivel_dificuldade(nivel_dificuldade)
    disponiveis = database.buscar_questoes_compartilhadas(
        user_id=user_id,
        tema=area_ou_tema,
        nivel=nivel,
        # Margem: linhas inválidas no pool não podem esconder as válidas seguintes.
        limite=min(90, quantidade + 20),
    )
    validas = 0
    for _, questao in disponiveis:
        try:
            _normalizar_questao(
                questao,
                validas + 1,
                _nivel_questao_cache(questao, nivel),
            )
        except (SimuladoError, TypeError, ValueError):
            continue
        validas += 1
    return validas >= quantidade


def _gerar_questoes_total(
    area_ou_tema: str,
    total_qtd: int,
    nivel_dificuldade: str,
    numero_inicial: int = 1,
    user_id: int | None = None,
) -> list[dict[str, Any]]:
    if (
        not (area_ou_tema or "").strip()
        or isinstance(total_qtd, bool)
        or not isinstance(total_qtd, int)
        or not (0 <= total_qtd <= MAX_SIMULADO)
        or isinstance(numero_inicial, bool)
        or not isinstance(numero_inicial, int)
        or numero_inicial < 1
    ):
        raise SimuladoError("Parâmetros inválidos para gerar questões.")
    area_ou_tema = " ".join(area_ou_tema.split())[:300]
    if total_qtd == 0:
        return []

    import database

    user_id = (
        user_id
        if isinstance(user_id, int) and not isinstance(user_id, bool) and user_id > 0
        else None
    )
    nivel = resolver_nivel_dificuldade(nivel_dificuldade)
    todas: list[dict[str, Any]] = []
    hashes_usados = (
        database.listar_hashes_questoes_vistas(user_id)
        if user_id is not None
        else set()
    )
    erro_geracao: Exception | None = None

    def adicionar(questao: dict[str, Any], hash_existente: str | None = None) -> bool:
        if len(todas) >= total_qtd:
            return False
        numero = numero_inicial + len(todas)
        nivel_item = _nivel_questao_cache(questao, nivel)
        normalizada = _normalizar_questao(questao, numero, nivel_item)
        assinatura = hash_existente or _hash_questao(normalizada)
        if assinatura in hashes_usados:
            return False
        normalizada["numero"] = numero
        todas.append(normalizada)
        hashes_usados.add(assinatura)
        return True

    if user_id is not None:
        for questao_hash, questao in database.buscar_questoes_compartilhadas(
            user_id=user_id,
            tema=area_ou_tema,
            nivel=nivel,
            limite=min(90, total_qtd + 20),
        ):
            try:
                adicionar(questao, questao_hash)
            except (SimuladoError, TypeError, ValueError) as exc:
                logger.warning(
                    "Questão compartilhada inválida ignorada: hash=%s tipo=%s detalhe=%s",
                    questao_hash,
                    type(exc).__name__,
                    str(exc)[:300],
                )
        if todas:
            logger.info(
                "cache_hit questões | user_id=%s tema=%s quantidade=%s nível=%s",
                user_id,
                area_ou_tema[:120],
                len(todas),
                nivel,
            )

    max_chamadas = max(1, (total_qtd + TAMANHO_LOTE_SIMULADO - 1) // TAMANHO_LOTE_SIMULADO + 2)
    chamadas = 0
    sem_progresso = 0
    while len(todas) < total_qtd and chamadas < max_chamadas:
        deficit = total_qtd - len(todas)
        tamanho_lote = min(TAMANHO_LOTE_SIMULADO, deficit)
        quantidade_pedida = min(
            MAX_QUESTOES_POR_REQUISICAO,
            tamanho_lote + MARGEM_SEGURANCA_QUESTOES,
        )
        contextos_anteriores = [item["texto_apoio"][:220] for item in todas[-20:]]
        chamadas += 1
        try:
            itens_gerados = _solicitar_lote_questoes_ia(
                area_ou_tema,
                quantidade_pedida,
                numero_inicial + len(todas),
                nivel,
                contextos_anteriores=contextos_anteriores,
            )
        except (ErroProvedorAI, SimuladoError) as exc:
            erro_geracao = exc
            logger.warning(
                "Geração de questões falhou; tentando pool compartilhado: "
                "user_id=%s tipo=%s detalhe=%s",
                user_id,
                type(exc).__name__,
                str(exc)[:400],
            )
            if user_id is not None:
                disponiveis = database.buscar_questoes_compartilhadas(
                    user_id=user_id,
                    tema=area_ou_tema,
                    nivel=nivel,
                    limite=min(90, total_qtd - len(todas) + 20),
                    hashes_excluir=list(hashes_usados),
                    incluir_outras_areas=True,
                )
                if disponiveis:
                    logger.info(
                        "cache_hit fallback questões | user_id=%s quantidade=%s",
                        user_id,
                        len(disponiveis),
                    )
                for questao_hash, questao in disponiveis:
                    try:
                        adicionar(questao, questao_hash)
                    except (SimuladoError, TypeError, ValueError) as cache_exc:
                        logger.warning(
                            "Questão ampla do pool inválida ignorada: hash=%s tipo=%s detalhe=%s",
                            questao_hash,
                            type(cache_exc).__name__,
                            str(cache_exc)[:300],
                        )
            break

        hashes_lote = [_hash_questao(item) for item in itens_gerados]
        if user_id is not None and itens_gerados:
            try:
                database.salvar_questoes_compartilhadas(
                    area_ou_tema,
                    itens_gerados,
                    hashes_lote,
                )
            except Exception:
                # Pool é otimização; não pode derrubar questões já geradas.
                logger.exception("Não foi possível salvar questões no pool compartilhado.")

        adicionadas = 0
        for item, questao_hash in zip(itens_gerados, hashes_lote):
            if adicionadas >= tamanho_lote:
                break
            if adicionar(item, questao_hash):
                adicionadas += 1
            if len(todas) == total_qtd:
                break
        if adicionadas:
            sem_progresso = 0
        else:
            sem_progresso += 1
            if sem_progresso >= 2:
                logger.warning(
                    "Geração interrompida sem questões inéditas: tema=%s user_id=%s chamadas=%s",
                    area_ou_tema,
                    user_id,
                    chamadas,
                )
                break

    if not todas:
        if erro_geracao is not None:
            raise erro_geracao
        raise SimuladoError("Não foi possível obter nenhuma questão inédita para este pedido.")

    if user_id is not None:
        hashes_entregues = [_hash_questao(item) for item in todas]
        try:
            database.registrar_questoes_vistas(user_id, hashes_entregues)
        except Exception:
            logger.exception("Não foi possível registrar questões vistas: user_id=%s", user_id)
    if len(todas) < total_qtd:
        logger.warning(
            "Simulado parcial entregue: user_id=%s solicitado=%s disponível=%s",
            user_id,
            total_qtd,
            len(todas),
        )
    return todas[:total_qtd]


def _criar_estilos_pdf():
    styles = getSampleStyleSheet()
    cor_primaria = colors.HexColor("#1E3A8A")
    cor_borda = colors.HexColor("#CBD5E1")
    cor_fundo_box = colors.HexColor("#F8FAFC")
    return {
        "cor_primaria": cor_primaria,
        "cor_borda": cor_borda,
        "cor_fundo_box": cor_fundo_box,
        "selo": ParagraphStyle("Selo", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=cor_primaria, spaceAfter=3),
        "titulo": ParagraphStyle("Titulo", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=colors.HexColor("#0F172A"), spaceAfter=5),
        "meta": ParagraphStyle("Meta", parent=styles["Normal"], fontName="Helvetica", fontSize=10.5, leading=15, textColor=colors.HexColor("#374151"), spaceAfter=11),
        "secao": ParagraphStyle("Secao", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=cor_primaria, spaceBefore=11, spaceAfter=5),
        "questao_cab": ParagraphStyle("QCab", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=cor_primaria, spaceBefore=11, spaceAfter=5),
        "corpo": ParagraphStyle("Corpo", parent=styles["Normal"], fontName="Helvetica", fontSize=11.5, leading=17, textColor=colors.HexColor("#111827"), alignment=TA_JUSTIFY, spaceAfter=7),
        "resposta_direta": ParagraphStyle("RespostaDireta", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=12, leading=17, textColor=colors.HexColor("#0F172A"), alignment=TA_LEFT, spaceAfter=4),
        "grade_cab": ParagraphStyle("GradeCab", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=colors.white, alignment=TA_CENTER),
        "grade_rotulo": ParagraphStyle("GradeRotulo", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=colors.HexColor("#0B1B37"), alignment=TA_CENTER),
        "grade_marca": ParagraphStyle("GradeMarca", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=colors.white, alignment=TA_CENTER),
        "grade_nota": ParagraphStyle("GradeNota", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=colors.HexColor("#0B1B37"), alignment=TA_CENTER),
        "comando": ParagraphStyle("Comando", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=12, leading=16, textColor=colors.HexColor("#0F172A"), spaceAfter=7),
        "alt": ParagraphStyle("Alt", parent=styles["Normal"], fontName="Helvetica", fontSize=11, leading=15.5, textColor=colors.HexColor("#1F2937"), leftIndent=10, spaceAfter=4),
        "gabarito": ParagraphStyle("Gab", parent=styles["Normal"], fontName="Helvetica", fontSize=11.5, leading=17, textColor=colors.HexColor("#111827"), alignment=TA_JUSTIFY, spaceAfter=10),
        "celula_esq": ParagraphStyle("CEsq", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=9.5, leading=13, textColor=colors.HexColor("#0F172A"), alignment=TA_LEFT),
        "celula_dir": ParagraphStyle("CDir", parent=styles["Normal"], fontName="Helvetica", fontSize=9.5, leading=13, textColor=colors.HexColor("#111827"), alignment=TA_LEFT),
    }


def _escapar_html(txt: str) -> str:
    # _limpar_texto_resumo troca símbolos que a Helvetica não tem (emoji, setas,
    # gregas) por texto; sem isso o PDF mostrava glifos errados.
    limpo = _limpar_texto_resumo(txt)
    return limpo.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>")


_SUBSTITUICOES_SIMBOLOS_RESUMO = str.maketrans(
    {
        "•": "-",
        "▪": "-",
        "●": "-",
        "·": "-",
        "→": "->",
        "⇒": "->",
        "↔": "<->",
        "≤": "<=",
        "≥": ">=",
        "≠": "!=",
        "≈": "~=",
        "×": "x",
        "÷": "/",
        "−": "-",
        "–": "-",
        "—": "-",
        "…": "...",
        "π": "pi",
        "Π": "Pi",
        "√": "raiz de ",
        "∑": "soma",
        "∞": "infinito",
        "α": "alfa",
        "β": "beta",
        "Δ": "Delta ",
        "δ": "delta ",
        "θ": "teta ",
        "λ": "lambda ",
        "μ": "mu ",
        "σ": "sigma ",
        "°": " graus",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "₂": "2",
        "₃": "3",
        "₄": "4",
        "₅": "5",
        "₆": "6",
        "₇": "7",
        "₈": "8",
        "₉": "9",
        "₀": "0",
        "₁": "1",
    }
)


def _limpar_texto_resumo(valor: Any) -> str:
    texto = unicodedata.normalize(
        "NFC",
        str(valor or ""),
    ).translate(_SUBSTITUICOES_SIMBOLOS_RESUMO)
    return "".join(
        caractere
        for caractere in texto
        if caractere in "\n\t"
        or (
            ord(caractere) <= 0xFF
            and not unicodedata.category(caractere).startswith("C")
        )
    ).replace("raiz raiz de ", "raiz de ").strip()


def _desenhar_paragrafo_capa(
    canvas,
    texto: str,
    x: float,
    topo: float,
    largura: float,
    estilo: ParagraphStyle,
) -> float:
    paragrafo = Paragraph(_escapar_html(texto), estilo)
    _, altura = paragrafo.wrap(largura, 120)
    paragrafo.drawOn(canvas, x, topo - altura)
    return altura


def _desenhar_capa_pdf(
    canvas,
    doc,
    titulo: str,
    subtitulo: str,
    etiqueta: str,
    nome_aluno: str | None = None,
) -> None:
    largura, altura = doc.pagesize
    canvas.saveState()

    canvas.setFillColor(COR_CAPA_FUNDO)
    canvas.rect(0, 0, largura, altura, fill=1, stroke=0)

    canvas.setFillColor(colors.Color(0.25, 0.19, 0.22, alpha=0.9))
    canvas.circle(largura + 12, altura - 155, 180, fill=1, stroke=0)
    canvas.setFillColor(colors.Color(0.23, 0.17, 0.20, alpha=0.9))
    canvas.circle(-15, 72, 125, fill=1, stroke=0)

    faixas = [
        (COR_CAPA_CIANO, 0.25),
        (COR_CAPA_AMARELA, 0.25),
        (colors.white, 0.25),
        (colors.HexColor("#EB62A4"), 0.25),
    ]
    x_faixa = 0
    for cor, proporcao in faixas:
        canvas.setFillColor(cor)
        canvas.rect(x_faixa, altura - 7, largura * proporcao, 7, fill=1, stroke=0)
        x_faixa += largura * proporcao

    canvas.saveState()
    canvas.setFillColor(colors.Color(0.23, 0.51, 0.96, alpha=0.08))
    canvas.setFont("Helvetica-Bold", 43)
    canvas.translate(largura / 2, altura / 2)
    canvas.rotate(32)
    for y in (-215, -65, 85, 235):
        canvas.drawCentredString(0, y, MARCA_DAGUA_TEXTO)
    canvas.restoreState()

    margem = 1.6 * cm
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawString(margem, altura - 1.7 * cm, "EXAME NACIONAL DA SUA VIRADA")
    canvas.setFillColor(colors.HexColor("#D8E1F1"))
    canvas.setFont("Helvetica", 10.5)
    canvas.drawString(margem, altura - 2.25 * cm, "Material de estudos • preparação para o ENEM")

    canvas.setFillColor(colors.white)
    canvas.saveState()
    canvas.translate(margem - 3, altura - 8.05 * cm)
    canvas.scale(1.2, 1)
    canvas.setFont("Helvetica-Bold", 78)
    canvas.drawString(0, 0, "APROVA")
    canvas.restoreState()
    canvas.setFillColor(COR_CAPA_LARANJA)
    canvas.saveState()
    canvas.translate(margem - 2, altura - 12.0 * cm)
    canvas.scale(1.5, 1)
    canvas.setFont("Helvetica-Bold", 110)
    canvas.drawString(0, 0, "800+")
    canvas.restoreState()
    canvas.setStrokeColor(COR_CAPA_AMARELA)
    canvas.setLineWidth(4)
    canvas.line(margem, altura - 13.0 * cm, margem + 6.8 * cm, altura - 13.0 * cm)
    canvas.setFillColor(colors.HexColor("#E0E7F1"))
    canvas.setFont("Helvetica", 11)
    canvas.drawString(margem, altura - 13.55 * cm, "Conteúdo pensado para a sua próxima conquista")

    estilo_titulo = ParagraphStyle(
        "CapaAprovaTitulo",
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=27,
        textColor=colors.white,
        spaceAfter=0,
    )
    estilo_subtitulo = ParagraphStyle(
        "CapaAprovaSubtitulo",
        fontName="Helvetica",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#DCE5F2"),
        spaceAfter=0,
    )
    _desenhar_paragrafo_capa(
        canvas,
        titulo,
        margem,
        altura - 14.0 * cm,
        8.0 * cm,
        estilo_titulo,
    )
    _desenhar_paragrafo_capa(
        canvas,
        subtitulo,
        margem,
        altura - 16.2 * cm,
        8.0 * cm,
        estilo_subtitulo,
    )

    etiqueta_exibida = " ".join(_limpar_texto_resumo(etiqueta).split())[:38] or "MATERIAL ENEM"
    caixa_x = largura - 7.3 * cm
    caixa_y = altura - 14.0 * cm
    canvas.setFillColor(COR_CAPA_AMARELA)
    canvas.roundRect(caixa_x, caixa_y, 6.1 * cm, 0.92 * cm, 0.28 * cm, fill=1, stroke=0)
    canvas.setFillColor(COR_CAPA_FUNDO)
    tamanho_fonte = 10.5
    while (
        canvas.stringWidth(etiqueta_exibida.upper(), "Helvetica-Bold", tamanho_fonte)
        > 5.7 * cm
        and tamanho_fonte > 7
    ):
        tamanho_fonte -= 0.5
    canvas.setFont("Helvetica-Bold", tamanho_fonte)
    canvas.drawCentredString(
        caixa_x + 3.05 * cm,
        caixa_y + 0.33 * cm,
        etiqueta_exibida.upper(),
    )

    cartao_x = largura - 8.5 * cm
    cartao_y = 7.1 * cm
    cartao_largura = 6.9 * cm
    cartao_altura = 7.75 * cm
    canvas.setFillColor(colors.white)
    canvas.roundRect(
        cartao_x,
        cartao_y,
        cartao_largura,
        cartao_altura,
        0.35 * cm,
        fill=1,
        stroke=0,
    )
    canvas.setFillColor(COR_CAPA_FUNDO)
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawCentredString(
        cartao_x + cartao_largura / 2,
        cartao_y + cartao_altura - 0.52 * cm,
        "CADERNO APROVA 800+",
    )
    letras = ("A", "B", "C", "D", "E")
    for indice in range(6):
        y = cartao_y + cartao_altura - (1.2 + indice * 0.75) * cm
        canvas.setFont("Helvetica-Bold", 8.5)
        canvas.drawString(cartao_x + 0.32 * cm, y - 0.07 * cm, f"{indice + 1:02d}")
        resposta = (indice * 3 + 2) % len(letras)
        for coluna, letra in enumerate(letras):
            centro_x = cartao_x + (1.55 + coluna * 0.94) * cm
            canvas.setStrokeColor(colors.HexColor("#26354C"))
            canvas.setLineWidth(0.6)
            if coluna == resposta:
                canvas.setFillColor(COR_CAPA_LARANJA)
                canvas.circle(centro_x, y, 0.23 * cm, fill=1, stroke=0)
                canvas.setFillColor(colors.white)
            else:
                canvas.setFillColor(colors.white)
                canvas.circle(centro_x, y, 0.23 * cm, fill=1, stroke=1)
                canvas.setFillColor(COR_CAPA_FUNDO)
            canvas.setFont("Helvetica-Bold", 8)
            canvas.drawCentredString(centro_x, y - 0.07 * cm, letra)

    canvas.setFillColor(colors.HexColor("#59BCE8"))
    canvas.setFont("Helvetica-Bold", 9)
    nome = " ".join(_limpar_texto_resumo(nome_aluno).split())[:48]
    if nome:
        canvas.drawString(margem, 6.1 * cm, f"PREPARADO PARA: {nome}")
    else:
        canvas.drawString(margem, 6.1 * cm, "NOME DO(A) PARTICIPANTE")
    canvas.setStrokeColor(colors.HexColor("#AAB8CB"))
    canvas.setLineWidth(0.7)
    canvas.line(margem, 5.7 * cm, largura - margem, 5.7 * cm)
    canvas.setFillColor(colors.HexColor("#59BCE8"))
    canvas.setFont("Helvetica-Bold", 8.5)
    canvas.drawString(margem, 5.05 * cm, "CURSO E UNIVERSIDADE DOS SONHOS")
    canvas.line(margem, 4.68 * cm, largura - margem, 4.68 * cm)
    canvas.drawString(margem, 4.05 * cm, "DATA DE INÍCIO")
    canvas.line(margem, 3.68 * cm, largura - margem, 3.68 * cm)

    canvas.setFillColor(COR_CAPA_AMARELA)
    canvas.roundRect(margem - 0.35 * cm, 1.75 * cm, largura - 2 * margem + 0.7 * cm, 0.62 * cm, 0.18 * cm, fill=1, stroke=0)
    canvas.setFillColor(COR_CAPA_FUNDO)
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawCentredString(
        largura / 2,
        1.97 * cm,
        "Feito para estudar com foco, constância e estratégia.",
    )
    canvas.setFillColor(COR_CAPA_AMARELA)
    canvas.setFont("Helvetica-Oblique", 9.5)
    canvas.drawCentredString(
        largura / 2,
        1.12 * cm,
        "Avance no seu ritmo: constância vale mais que pressa.",
    )
    canvas.setFillColor(colors.HexColor("#DCE5F2"))
    canvas.setFont("Helvetica", 8)
    canvas.drawCentredString(
        largura / 2,
        0.55 * cm,
        "© 2026 Aprova 800+ • Todos os direitos reservados",
    )
    canvas.restoreState()


def _montar_pdf_com_capa(
    doc: SimpleDocTemplate,
    story: list[Any],
    titulo: str,
    subtitulo: str = "",
    etiqueta: str = "",
    nome_aluno: str | None = None,
) -> None:
    story.insert(0, PageBreak())

    def desenhar_capa(canvas, documento):
        _desenhar_capa_pdf(
            canvas,
            documento,
            titulo,
            subtitulo,
            etiqueta,
            nome_aluno,
        )

    doc.build(
        story,
        onFirstPage=desenhar_capa,
        onLaterPages=_desenhar_marca_dagua_em_todos_pdfs,
    )


def _montar_pdf_prova_bytes(
    questoes: list[dict[str, Any]],
    area_ou_tema: str,
    nivel_dificuldade: str,
    cabecalho_rotulo: str = f"{NOME_BOT.upper()} • CADERNO DE SIMULADO (REFERÊNCIA ENEM 2025)",
    nome_aluno: str | None = None,
) -> tuple[io.BytesIO, list[dict[str, Any]]]:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.9 * cm, bottomMargin=1.9 * cm)
    est = _criar_estilos_pdf()
    story: list[Any] = [
        Paragraph(_escapar_html(cabecalho_rotulo), est["selo"]),
        Paragraph(_escapar_html(area_ou_tema), est["titulo"]),
        Paragraph(
            f"<b>Data:</b> {datetime.datetime.now().strftime('%d/%m/%Y')} "
            f"&nbsp;|&nbsp; <b>Nível:</b> {_escapar_html(nivel_dificuldade)}"
            + (
                f" &nbsp;|&nbsp; <b>Aluno:</b> {_escapar_html(nome_aluno)}"
                if nome_aluno
                else ""
            ),
            est["meta"],
        ),
        HRFlowable(width="100%", thickness=1.2, color=est["cor_primaria"], spaceAfter=10),
    ]
    gabaritos: list[dict[str, Any]] = []
    for idx, q in enumerate(questoes, start=1):
        num = q.get("numero") if isinstance(q.get("numero"), int) else idx
        disciplina = str(q.get("disciplina") or "Geral").strip()
        assunto = str(q.get("assunto") or area_ou_tema).strip()
        inc = _normalizar_incidencia(q.get("incidencia_pct"))
        gab = str(q.get("gabarito") or "A").strip().upper()
        if gab not in ("A", "B", "C", "D", "E"):
            gab = "A"
        gabaritos.append(
            {
                "q_rotulo": f"Q{num:02d}",
                "disciplina": disciplina,
                "assunto": assunto,
                "habilidade": str(q.get("habilidade") or "").strip(),
                "raciocinio_central": str(q.get("raciocinio_central") or "").strip(),
                "incidencia_pct": inc,
                "gabarito": gab,
                "comentario": str(q.get("comentario") or "").strip(),
            }
        )
        story.append(Paragraph(f"QUESTÃO {num:02d} • <font color='#0F172A'>{_escapar_html(assunto)}</font> <font color='#0F766E'><b>[{_escapar_html(inc)}]</b></font>", est["questao_cab"]))
        if q.get("texto_apoio"):
            story.append(Paragraph(_escapar_html(q["texto_apoio"]), est["corpo"]))
        if q.get("comando"):
            story.append(Paragraph(_escapar_html(q["comando"]), est["comando"]))
        alts = _normalizar_alternativas(q.get("alternativas"))
        for l in ("A", "B", "C", "D", "E"):
            story.append(Paragraph(f"<b>{l})</b> {_escapar_html(alts[l])}", est["alt"]))
        story.append(Spacer(1, 6))
        story.append(HRFlowable(width="100%", thickness=0.5, color=est["cor_borda"], spaceAfter=4))
    _montar_pdf_com_capa(
        doc,
        story,
        "Simulado ENEM",
        area_ou_tema,
        nivel_dificuldade,
        nome_aluno,
    )
    buffer.seek(0)
    return buffer, gabaritos


def _montar_pdf_gabarito_bytes(
    gabaritos: list[dict[str, Any]],
    area_ou_tema: str,
    nivel_dificuldade: str = "",
    nome_aluno: str | None = None,
) -> io.BytesIO:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.9 * cm, bottomMargin=1.9 * cm)
    est = _criar_estilos_pdf()
    story: list[Any] = [
        Paragraph(f"{NOME_BOT.upper()} • GABARITO E RESOLUÇÃO DETALHADA", est["selo"]),
        Paragraph(f"Gabarito — {_escapar_html(area_ou_tema)}", est["titulo"]),
        Paragraph(
            " &nbsp;|&nbsp; ".join(
                texto
                for texto in (
                    f"<b>Nível:</b> {_escapar_html(nivel_dificuldade)}" if nivel_dificuldade else "",
                    f"<b>Aluno:</b> {_escapar_html(nome_aluno)}" if nome_aluno else "",
                )
                if texto
            ),
            est["meta"],
        ) if nivel_dificuldade or nome_aluno else Spacer(1, 0),
        HRFlowable(width="100%", thickness=1.2, color=est["cor_primaria"], spaceAfter=10),
    ]
    largura_util = A4[0] - (3.6 * cm)
    for ini in range(0, len(gabaritos), 15):
        fatia = gabaritos[ini : ini + 15]
        larg_col = max(0.75 * cm, (largura_util - 2.1 * cm) / len(fatia))
        tab = Table([["Questão"] + [x["q_rotulo"] for x in fatia], ["Gabarito"] + [x["gabarito"] for x in fatia]], colWidths=[2.1 * cm] + [larg_col] * len(fatia))
        tab.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), est["cor_primaria"]),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("BACKGROUND", (0, 1), (-1, 1), est["cor_fundo_box"]),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.0),
            ("GRID", (0, 0), (-1, -1), 0.6, est["cor_borda"]),
        ]))
        story.extend([tab, Spacer(1, 8)])
    for item in gabaritos:
        story.append(
            Paragraph(
                f"<b>{item['q_rotulo']} • {_escapar_html(item['assunto'])} "
                f"[{_escapar_html(item['incidencia_pct'])}] — Gabarito {item['gabarito']}</b><br/>"
                f"<b>Habilidade:</b> {_escapar_html(item['habilidade'])}<br/>"
                f"<b>Raciocínio:</b> {_escapar_html(item['raciocinio_central'])}<br/>"
                f"<b>Resolução:</b> {_escapar_html(item['comentario'])}",
                est["gabarito"],
            )
        )
    _montar_pdf_com_capa(
        doc,
        story,
        "Gabarito Comentado",
        area_ou_tema,
        nivel_dificuldade or "Resoluções detalhadas",
        nome_aluno,
    )
    buffer.seek(0)
    return buffer


def gerar_simulado_pdf(
    tema_ou_area: str,
    qtd: int = 10,
    nome_aluno: str | None = None,
    nivel_dificuldade: str = "Misto (Fácil, Médio e Difícil)",
    numero_inicial: int = 1,
    user_id: int | None = None,
) -> tuple[io.BytesIO, io.BytesIO, str]:
    tema_limpo = " ".join((tema_ou_area or "").split())[:300]
    if (
        not tema_limpo
        or isinstance(qtd, bool)
        or not isinstance(qtd, int)
        or not (0 <= qtd <= MAX_SIMULADO)
    ):
        raise SimuladoError("Parâmetros inválidos para simulado.")
    nivel = resolver_nivel_dificuldade(nivel_dificuldade)
    questoes = _gerar_questoes_total(
        tema_limpo,
        qtd,
        nivel,
        numero_inicial=numero_inicial,
        user_id=user_id,
    )
    pdf_prova, gabaritos = _montar_pdf_prova_bytes(
        questoes,
        tema_limpo,
        nivel,
        nome_aluno=nome_aluno,
    )
    pdf_gabarito = _montar_pdf_gabarito_bytes(
        gabaritos,
        tema_limpo,
        nivel_dificuldade=nivel,
        nome_aluno=nome_aluno,
    )
    if len(questoes) < qtd:
        resumo = f"Simulado {NOME_BOT} parcial ({len(questoes)} de {qtd} questões)"
    else:
        resumo = f"Simulado {NOME_BOT} pronto ({len(questoes)}q)"
    return pdf_prova, pdf_gabarito, resumo


def gerar_questoes_pdf(
    tema_ou_area: str,
    qtd: int = 5,
    nome_aluno: str | None = None,
    nivel_dificuldade: str = "Misto (Fácil, Médio e Difícil)",
    user_id: int | None = None,
) -> tuple[io.BytesIO, str]:
    tema_limpo = " ".join((tema_ou_area or "").split())[:300]
    if (
        not tema_limpo
        or isinstance(qtd, bool)
        or not isinstance(qtd, int)
        or not (MIN_QUESTOES <= qtd <= MAX_QUESTOES)
    ):
        raise SimuladoError("Parâmetros inválidos para questões.")
    nivel = resolver_nivel_dificuldade(nivel_dificuldade)
    questoes = _gerar_questoes_total(
        tema_limpo,
        qtd,
        nivel,
        user_id=user_id,
    )
    _, gabaritos = _montar_pdf_prova_bytes(
        questoes,
        f"Questões: {tema_limpo}",
        nivel,
        f"{NOME_BOT.upper()} • TREINO DE QUESTÕES",
        nome_aluno,
    )
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.9 * cm, bottomMargin=1.9 * cm)
    est = _criar_estilos_pdf()
    story: list[Any] = [
        Paragraph(f"{NOME_BOT.upper()} • TREINO DE QUESTÕES", est["selo"]),
        Paragraph(_escapar_html(tema_limpo), est["titulo"]),
        Paragraph(
            f"<b>Nível:</b> {_escapar_html(nivel)}"
            + (
                f" &nbsp;|&nbsp; <b>Aluno:</b> {_escapar_html(nome_aluno)}"
                if nome_aluno
                else ""
            ),
            est["meta"],
        ),
        HRFlowable(width="100%", thickness=1.2, color=est["cor_primaria"], spaceAfter=8),
    ]
    for idx, q in enumerate(questoes, start=1):
        alts = _normalizar_alternativas(q.get("alternativas"))
        story.append(Paragraph(f"<b>Q{idx:02d} • {_escapar_html(q.get('assunto') or tema_limpo)}</b>", est["questao_cab"]))
        story.append(Paragraph(_escapar_html(q.get("texto_apoio") or ""), est["corpo"]))
        story.append(Paragraph(_escapar_html(q.get("comando") or ""), est["comando"]))
        for l in ("A", "B", "C", "D", "E"):
            story.append(Paragraph(f"<b>{l})</b> {_escapar_html(alts[l])}", est["alt"]))
    story.append(PageBreak())
    story.append(Paragraph("GABARITO COMENTADO", est["titulo"]))
    for item in gabaritos:
        story.append(Paragraph(f"<b>{item['q_rotulo']} ({item['gabarito']})</b> — {_escapar_html(item['comentario'])}", est["gabarito"]))
    _montar_pdf_com_capa(
        doc,
        story,
        "Treino de Questões",
        tema_limpo,
        nivel,
        nome_aluno,
    )
    buffer.seek(0)
    if len(questoes) < qtd:
        return buffer, f"Questões parciais ({len(questoes)} de {qtd})"
    return buffer, f"Questões prontas ({len(questoes)}q)"


def montar_pdf_resumo_de_dados(dados: dict[str, Any], assunto_fallback: str) -> tuple[io.BytesIO, str]:
    if not isinstance(dados, dict):
        dados = {}
    subtopicos = dados.get("subtopicos")
    if not isinstance(subtopicos, list):
        subtopicos = []
    exemplos: list[str] = []
    perguntas_raw = dados.get("exemplos_perguntas")
    if isinstance(perguntas_raw, str):
        perguntas_raw = [perguntas_raw]
    elif not isinstance(perguntas_raw, list):
        perguntas_raw = []
    for pergunta in perguntas_raw:
        pergunta_limpa = _limpar_texto_resumo(pergunta)
        if pergunta_limpa:
            exemplos.append(pergunta_limpa)
        if len(exemplos) == 4:
            break
    if len(exemplos) < 3:
        exemplos = list(EXEMPLOS_PERGUNTAS_RESUMO_PADRAO[:4])
    checklist = dados.get("checklist_revisao")
    if isinstance(checklist, str):
        checklist = [checklist]
    elif not isinstance(checklist, list):
        checklist = []
    titulo_doc = _limpar_texto_resumo(dados.get("titulo") or assunto_fallback)
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.9 * cm, bottomMargin=1.9 * cm)
    est = _criar_estilos_pdf()
    story: list[Any] = [Paragraph(f"{NOME_BOT.upper()} - RESUMO APROFUNDADO", est["selo"]), Paragraph(_escapar_html(titulo_doc), est["titulo"]), HRFlowable(width="100%", thickness=1.2, color=est["cor_primaria"], spaceAfter=10)]
    resposta_direta = _limpar_texto_resumo(dados.get("resposta_direta") or "")
    if resposta_direta:
        quadro_resposta = Table(
            [[Paragraph(_escapar_html(resposta_direta), est["resposta_direta"])]],
            colWidths=[A4[0] - (3.6 * cm)],
        )
        quadro_resposta.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), est["cor_fundo_box"]),
                    ("BOX", (0, 0), (-1, -1), 0.8, est["cor_borda"]),
                    ("LINEBEFORE", (0, 0), (0, -1), 3, est["cor_primaria"]),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 9),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                ]
            )
        )
        story.extend([
            Paragraph("Resposta direta ao pedido", est["secao"]),
            quadro_resposta,
            Spacer(1, 9),
        ])
    for sub in subtopicos:
        if isinstance(sub, dict):
            subtitulo = _limpar_texto_resumo(sub.get("subtitulo") or "Tópico")
            conteudo = _limpar_texto_resumo(sub.get("conteudo") or "")
            story.append(Paragraph(_escapar_html(subtitulo), est["secao"]))
            story.append(Paragraph(_escapar_html(conteudo), est["corpo"]))
    story.append(Paragraph("Exemplos de Perguntas (Curiosidade - Dúvida Técnica)", est["secao"]))
    for ex in exemplos:
        story.append(Paragraph(f"- {_escapar_html(ex)}", est["alt"]))
    if checklist:
        story.append(Paragraph("Checklist de Revisão", est["secao"]))
        for it in checklist:
            story.append(Paragraph(f"- {_escapar_html(_limpar_texto_resumo(it))}", est["alt"]))
    _montar_pdf_com_capa(
        doc,
        story,
        "Resumo Aprofundado",
        titulo_doc,
        "CONTEÚDO + REVISÃO",
    )
    buffer.seek(0)
    return buffer, titulo_doc


def gerar_resumo_pdf(assunto: str) -> tuple[io.BytesIO, str]:
    dados = gerar_resumo_aprofundado_subtopicos((assunto or "").strip())
    return montar_pdf_resumo_de_dados(dados, assunto)


def montar_pdf_proposta_redacao_de_dados(dados: dict[str, Any], tema_fallback: str | None = None, eixo_fallback: str | None = None) -> tuple[io.BytesIO, str]:
    dados = _validar_proposta_redacao(dados)
    frase = str(dados.get("frase_tematica") or tema_fallback or "Tema ENEM").strip()
    eixo = str(dados.get("eixo") or eixo_fallback or "ENEM").strip()
    motivadores = dados.get("textos_motivadores") or []
    checklist = dados.get("checklist_planejamento") or []
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.9 * cm, bottomMargin=1.9 * cm)
    est = _criar_estilos_pdf()
    largura_util = A4[0] - (3.6 * cm)
    story: list[Any] = [Paragraph(f"{NOME_BOT.upper()} • PROPOSTA DE REDAÇÃO", est["selo"]), Paragraph(_escapar_html(frase), est["titulo"]), Paragraph(f"<b>Eixo:</b> {_escapar_html(eixo)}", est["meta"]), HRFlowable(width="100%", thickness=1.2, color=est["cor_primaria"], spaceAfter=10)]
    for mot in motivadores:
        if isinstance(mot, dict):
            story.append(Paragraph(_escapar_html(f"{mot.get('rotulo', 'TEXTO')} — {mot.get('titulo', '')}"), est["secao"]))
            story.append(Paragraph(_escapar_html(mot.get("conteudo") or ""), est["corpo"]))
            box = Table([
                [Paragraph("<b>Fonte:</b>", est["celula_esq"]), Paragraph(_escapar_html(mot.get("fonte_ou_base") or "ENEM"), est["celula_dir"])],
                [Paragraph("<b>Como usar:</b>", est["celula_esq"]), Paragraph(_escapar_html(mot.get("como_usar") or ""), est["celula_dir"])],
            ], colWidths=[largura_util * 0.22, largura_util * 0.78])
            box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), est["cor_fundo_box"]), ("GRID", (0, 0), (-1, -1), 0.6, est["cor_borda"])]))
            story.extend([box, Spacer(1, 6)])
    if checklist:
        story.append(Paragraph("Checklist de Planejamento", est["secao"]))
        for item in checklist:
            story.append(Paragraph(f"• {_escapar_html(item)}", est["alt"]))
    _montar_pdf_com_capa(
        doc,
        story,
        "Proposta de Redação",
        frase,
        eixo,
    )
    buffer.seek(0)
    return buffer, frase


def gerar_proposta_redacao_pdf(tema_pedido: str | None = None, eixo_escolhido: str | None = None) -> tuple[io.BytesIO, str]:
    return montar_pdf_proposta_redacao_de_dados(gerar_proposta_redacao_com_dados_reais(tema_pedido, eixo_escolhido), tema_pedido, eixo_escolhido)


def montar_pdf_correcao_redacao(dados_corr: dict[str, Any], titulo_fallback: str = "Redação ENEM") -> tuple[io.BytesIO, str]:
    if not isinstance(dados_corr, dict):
        dados_corr = {}
    titulo = str(dados_corr.get("titulo_avaliacao") or f"{NOME_BOT} • Correção de Redação").strip()
    tema_inf = str(dados_corr.get("tema_informado") or "Não informado").strip()
    tabela_diag = dados_corr.get("tabela_diagnostico")
    if not isinstance(tabela_diag, list):
        tabela_diag = []
    repertorios = dados_corr.get("repertorios_recomendados")
    if not isinstance(repertorios, list):
        repertorios = []
    diag_geral = str(dados_corr.get("diagnostico_geral") or "").strip()
    competencias_raw = dados_corr.get("competencias")
    competencias = competencias_raw if isinstance(competencias_raw, list) else []
    soma = sum(_nota_para_faixa_redacao(c.get("nota")) for c in competencias if isinstance(c, dict))
    if any(isinstance(c, dict) for c in competencias):
        nota_total = soma
    else:
        # _nota_para_faixa_redacao é por competência (teto 200): usá-la no total
        # transformava 840 em 200.
        encontrado = re.search(r"-?\d+", str(dados_corr.get("nota_total") or ""))
        nota_total = max(0, min(1000, int(encontrado.group(0)))) if encontrado else 0

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm)
    est = _criar_estilos_pdf()
    largura_util = A4[0] - (3.0 * cm)
    story: list[Any] = [Paragraph(f"{NOME_BOT.upper()} • RELATÓRIO C1–C5", est["selo"]), Paragraph(_escapar_html(titulo), est["titulo"]), Paragraph(f"<b>Tema:</b> {_escapar_html(tema_inf)} &nbsp;|&nbsp; <b>Nota:</b> <b>{nota_total}/1000</b>", est["meta"]), HRFlowable(width="100%", thickness=1.2, color=est["cor_primaria"], spaceAfter=10)]

    faixas = [0, 40, 80, 120, 160, 200]
    azul_escuro = colors.HexColor("#0B1B37")
    grade = [[
        Paragraph("<b>COMP.</b>", est["grade_cab"]),
        *[
            Paragraph(f"<b>{faixa}</b>", est["grade_cab"])
            for faixa in faixas
        ],
        Paragraph("<b>NOTA</b>", est["grade_cab"]),
    ]]
    estilos_grade = [
        ("BACKGROUND", (0, 0), (-1, 0), azul_escuro),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("TEXTCOLOR", (0, 0), (-1, -1), azul_escuro),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.7, est["cor_borda"]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]
    for c in competencias:
        if isinstance(c, dict):
            nc = _nota_para_faixa_redacao(c.get("nota"))
            indice_faixa = min(
                range(len(faixas)),
                key=lambda indice: abs(faixas[indice] - nc),
            )
            indice_linha = len(grade)
            grade.append([
                Paragraph(
                    f"<b>{_escapar_html(c.get('codigo', ''))}</b>",
                    est["grade_rotulo"],
                ),
                *[
                    Paragraph(
                        "<b>X</b>" if indice == indice_faixa else "",
                        est["grade_marca"],
                    )
                    for indice in range(len(faixas))
                ],
                Paragraph(f"<b>{nc}</b>", est["grade_nota"]),
            ])
            indice_coluna_faixa = indice_faixa + 1
            estilos_grade.append((
                "BACKGROUND",
                (indice_coluna_faixa, indice_linha),
                (indice_coluna_faixa, indice_linha),
                azul_escuro,
            ))
    tab_g = Table(
        grade,
        colWidths=[largura_util * 0.14] + [largura_util * 0.12] * 6 + [largura_util * 0.14],
        repeatRows=1,
    )
    tab_g.setStyle(TableStyle(estilos_grade))
    story.extend([tab_g, Spacer(1, 10)])
    if diag_geral:
        story.extend([
            Paragraph("Síntese da avaliação", est["secao"]),
            Paragraph(_escapar_html(diag_geral), est["corpo"]),
        ])

    story.extend([
        PageBreak(),
        Paragraph("Análise detalhada por competência", est["titulo"]),
        Paragraph(
            "As notas são avaliadas separadamente. Cada comentário aponta evidências "
            "do texto e uma prioridade concreta de revisão.",
            est["meta"],
        ),
    ])
    rows_c = [[Paragraph("<b>COMP.</b>", est["celula_esq"]), Paragraph("<b>CRITÉRIO</b>", est["celula_esq"]), Paragraph("<b>NOTA</b>", est["celula_esq"]), Paragraph("<b>ANÁLISE</b>", est["celula_esq"])]]
    for c in competencias:
        if isinstance(c, dict):
            evidencias = c.get("evidencias_textuais") or []
            if isinstance(evidencias, str):
                evidencias = [evidencias]
            partes_analise = [
                _escapar_html(str(c.get("justificativa") or ""))
            ]
            if evidencias:
                partes_analise.append("<b>Evidências:</b> " + "<br/>".join(
                    f"“{_escapar_html(str(evidencia))}”" for evidencia in evidencias[:3]
                ))
            for rotulo, chave in (
                ("Ponto forte", "ponto_forte"),
                ("Principal lacuna", "lacuna_principal"),
                ("Prioridade", "acao_prioritaria"),
            ):
                valor = str(c.get(chave) or "").strip()
                if valor:
                    partes_analise.append(f"<b>{rotulo}:</b> {_escapar_html(valor)}")
            texto_analise = "<br/>".join(parte for parte in partes_analise if parte)
            rows_c.append([Paragraph(f"<b>{_escapar_html(c.get('codigo', ''))}</b>", est["celula_dir"]), Paragraph(_escapar_html(c.get("nome", "")), est["celula_dir"]), Paragraph(f"<b>{_nota_para_faixa_redacao(c.get('nota'))}/200</b>", est["celula_dir"]), Paragraph(texto_analise, est["celula_dir"])])
    tab_c = Table(
        rows_c,
        colWidths=[largura_util * 0.09, largura_util * 0.25, largura_util * 0.11, largura_util * 0.55],
        repeatRows=1,
    )
    tab_c.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), est["cor_primaria"]), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.6, est["cor_borda"])]))
    story.extend([tab_c, Spacer(1, 10)])

    if tabela_diag or repertorios:
        story.extend([
            PageBreak(),
            Paragraph("Plano de melhoria", est["titulo"]),
            Paragraph(
                "Use os apontamentos abaixo para revisar trechos específicos, sem "
                "substituir sua voz nem reescrever a redação inteira.",
                est["meta"],
            ),
        ])

    if tabela_diag:
        story.append(Paragraph("Diagnóstico localizado", est["secao"]))
        rows_d = [[Paragraph("<b>ONDE</b>", est["celula_esq"]), Paragraph("<b>PROBLEMA</b>", est["celula_esq"]), Paragraph("<b>AÇÃO</b>", est["celula_esq"]), Paragraph("<b>RESULTADO ESPERADO</b>", est["celula_esq"])]]
        for item in tabela_diag:
            if isinstance(item, dict):
                rows_d.append([
                    Paragraph(
                        "<br/>".join(
                            value for value in (
                                _escapar_html(item.get("onde_ocorre", "")),
                                f"<b>{_escapar_html(item.get('competencia', ''))}</b>"
                                if item.get("competencia") else "",
                            ) if value
                        ),
                        est["celula_dir"],
                    ),
                    Paragraph(_escapar_html(item.get("por_que_erro", "")), est["celula_dir"]),
                    Paragraph(_escapar_html(item.get("como_melhorar", "")), est["celula_dir"]),
                    Paragraph(_escapar_html(item.get("por_que_melhora", "")), est["celula_dir"]),
                ])
        tab_d = Table(
            rows_d,
            colWidths=[largura_util * 0.16, largura_util * 0.28, largura_util * 0.28, largura_util * 0.28],
            repeatRows=1,
        )
        tab_d.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), est["cor_primaria"]), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.6, est["cor_borda"])]))
        story.extend([tab_d, Spacer(1, 10)])

    if repertorios:
        story.append(Paragraph("Repertórios específicos e possíveis encaixes", est["secao"]))
        rows_r = [[Paragraph("<b>REFERÊNCIA CITADA</b>", est["celula_esq"]), Paragraph("<b>ALTERNATIVA</b>", est["celula_esq"]), Paragraph("<b>CONEXÃO COM O ARGUMENTO</b>", est["celula_esq"])]]
        for r in repertorios:
            if isinstance(r, dict):
                encaixe = str(r.get("onde_encaixar") or "").strip()
                motivo = str(r.get("por_que_e_melhor") or "").strip()
                conexao = "<br/>".join(
                    value for value in (
                        f"<b>Encaixe:</b> {_escapar_html(encaixe)}" if encaixe else "",
                        f"<b>Por que funciona:</b> {_escapar_html(motivo)}" if motivo else "",
                    ) if value
                )
                rows_r.append([
                    Paragraph(_escapar_html(r.get("repertorio_citado_aluno", "")), est["celula_dir"]),
                    Paragraph(f"<b>{_escapar_html(r.get('repertorio_melhor', ''))}</b>", est["celula_dir"]),
                    Paragraph(conexao, est["celula_dir"]),
                ])
        tab_r = Table(
            rows_r,
            colWidths=[largura_util * 0.22, largura_util * 0.36, largura_util * 0.42],
            repeatRows=1,
        )
        tab_r.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), est["cor_primaria"]), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.6, est["cor_borda"])]))
        story.extend([tab_r, Spacer(1, 10)])

    _montar_pdf_com_capa(
        doc,
        story,
        "Correção de Redação",
        tema_inf,
        f"NOTA {nota_total}/1000",
    )
    buffer.seek(0)
    return buffer, f"Nota: {nota_total}/1000 | Tema: {tema_inf} | {diag_geral}"


def montar_pdf_correcao_questoes(
    dados_corr: dict[str, Any],
    titulo_fallback: str = "Correção de questões",
) -> tuple[io.BytesIO, str]:
    if not isinstance(dados_corr, dict):
        dados_corr = {}
    questoes_raw = dados_corr.get("questoes")
    questoes = [
        item
        for item in (questoes_raw if isinstance(questoes_raw, list) else [])
        if isinstance(item, dict)
    ]
    if not questoes:
        raise SimuladoError("A correção não contém questões para montar o relatório.")

    titulo = str(dados_corr.get("titulo") or titulo_fallback).strip()
    acertos = sum(item.get("acertou") is True for item in questoes)
    erros = sum(item.get("acertou") is False for item in questoes)
    pendentes = len(questoes) - acertos - erros
    diagnostico = str(dados_corr.get("diagnostico_geral") or "").strip()
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.7 * cm,
        rightMargin=1.7 * cm,
        topMargin=1.9 * cm,
        bottomMargin=1.8 * cm,
    )
    est = _criar_estilos_pdf()
    story: list[Any] = [
        Paragraph(f"{NOME_BOT.upper()} • CORREÇÃO DE QUESTÕES", est["selo"]),
        Paragraph(_escapar_html(titulo), est["titulo"]),
        Paragraph(
            f"<b>Resultado:</b> {acertos} acerto(s), {erros} erro(s), "
            f"{pendentes} questão(ões) sem resposta legível.",
            est["meta"],
        ),
        HRFlowable(width="100%", thickness=1.2, color=est["cor_primaria"], spaceAfter=10),
    ]

    largura_util = A4[0] - (3.4 * cm)
    respondidas = acertos + erros
    aproveitamento = round(acertos * 100 / respondidas) if respondidas else 0
    resumo_resultado = Table(
        [[
            Paragraph(f"<b>{acertos}</b><br/>ACERTOS", est["celula_dir"]),
            Paragraph(f"<b>{erros}</b><br/>PONTOS A REVER", est["celula_dir"]),
            Paragraph(f"<b>{pendentes}</b><br/>NÃO IDENTIFICADAS", est["celula_dir"]),
            Paragraph(f"<b>{aproveitamento}%</b><br/>APROVEITAMENTO", est["celula_dir"]),
        ]],
        colWidths=[largura_util / 4] * 4,
    )
    resumo_resultado.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), est["cor_fundo_box"]),
                ("TEXTCOLOR", (0, 0), (-1, -1), est["cor_primaria"]),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BOX", (0, 0), (-1, -1), 0.8, est["cor_borda"]),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, est["cor_borda"]),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.extend([
        Paragraph("Visão geral do desempenho", est["secao"]),
        resumo_resultado,
        Spacer(1, 12),
    ])

    for item in questoes:
        acertou = item.get("acertou")
        status = "ACERTO" if acertou is True else "ERRO" if acertou is False else "NÃO IDENTIFICADA"
        cor_status = "#047857" if acertou is True else "#B91C1C" if acertou is False else "#92400E"
        numero = _escapar_html(item.get("numero") or "?")
        story.append(
            Paragraph(
                f"<b>QUESTÃO {numero} — <font color='{cor_status}'>{status}</font></b>",
                est["questao_cab"],
            )
        )
        resumo = str(item.get("questao_resumida") or "").strip()
        if resumo:
            story.append(Paragraph(_escapar_html(resumo), est["corpo"]))

        linhas = [
            [
                Paragraph("<b>Sua resposta</b>", est["celula_esq"]),
                Paragraph(_escapar_html(item.get("resposta_aluno") or "Não identificada"), est["celula_dir"]),
            ],
            [
                Paragraph("<b>Resposta correta</b>", est["celula_esq"]),
                Paragraph(_escapar_html(item.get("resposta_correta") or "Não identificável"), est["celula_dir"]),
            ],
            [
                Paragraph("<b>Conteúdo</b>", est["celula_esq"]),
                Paragraph(_escapar_html(item.get("topico") or "Não identificado"), est["celula_dir"]),
            ],
            [
                Paragraph("<b>Habilidade</b>", est["celula_esq"]),
                Paragraph(_escapar_html(item.get("habilidade") or item.get("topico") or "Não identificada"), est["celula_dir"]),
            ],
        ]
        tabela = Table(linhas, colWidths=[largura_util * 0.2, largura_util * 0.8])
        tabela.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), est["cor_fundo_box"]),
                    ("GRID", (0, 0), (-1, -1), 0.5, est["cor_borda"]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(tabela)

        analise = str(item.get("analise_resposta") or "").strip()
        if analise:
            story.extend([
                Paragraph("Leitura da sua resposta", est["secao"]),
                Paragraph(_escapar_html(analise), est["corpo"]),
            ])

        passos = item.get("passos_resolucao") or []
        if isinstance(passos, str):
            passos = [passos]
        elif not isinstance(passos, list):
            passos = []
        passos = [str(passo).strip() for passo in passos if str(passo).strip()]
        if passos:
            story.append(Paragraph("Resolução passo a passo", est["secao"]))
            for indice, passo in enumerate(passos[:5], start=1):
                story.append(
                    Paragraph(
                        f"<b>Etapa {indice}.</b> {_escapar_html(passo)}",
                        est["corpo"],
                    )
                )
            resolucao_final = str(item.get("resolucao") or "").strip()
            if resolucao_final:
                story.extend([
                    Paragraph("Síntese da resolução", est["secao"]),
                    Paragraph(_escapar_html(resolucao_final), est["corpo"]),
                ])
        else:
            story.extend([
                Paragraph("Resolução comentada", est["secao"]),
                Paragraph(
                    _escapar_html(item.get("resolucao") or "Confira o enunciado original."),
                    est["corpo"],
                ),
            ])

        acao_estudo = str(item.get("acao_estudo") or "").strip()
        if acao_estudo:
            story.extend([
                Paragraph("Próximo passo de estudo", est["secao"]),
                Paragraph(_escapar_html(acao_estudo), est["corpo"]),
            ])
        story.append(Spacer(1, 10))

    if diagnostico:
        story.extend(
            [
                Paragraph("Diagnóstico geral", est["secao"]),
                Paragraph(_escapar_html(diagnostico), est["corpo"]),
            ]
        )
    _montar_pdf_com_capa(
        doc,
        story,
        "Correção de Questões",
        titulo,
        f"{acertos} ACERTO(S) • {erros} ERRO(S)",
    )
    buffer.seek(0)
    resumo = f"Correção concluída: {acertos} acerto(s), {erros} erro(s), {pendentes} pendente(s)."
    return buffer, resumo