from __future__ import annotations
import json
import math
import re
import sqlite3
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any

BR_TZ = timezone(timedelta(hours=-3))
DB_NAME = "enem_2027.db"


class _ClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


def agora_br() -> datetime:
    return datetime.now(BR_TZ)


def get_conn() -> sqlite3.Connection:
    # Vários workers da fila + handlers escrevem ao mesmo tempo: sem
    # busy_timeout/WAL isso vira "database is locked" sob concorrência.
    conn = sqlite3.connect(DB_NAME, timeout=30.0, factory=_ClosingConnection)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS usuarios (
                user_id INTEGER PRIMARY KEY,
                username TEXT,
                nome_telegram TEXT,
                nome_cadastro TEXT,
                vip_expira_em TEXT,
                criado_em TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS materiais (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                tipo TEXT NOT NULL,
                titulo TEXT NOT NULL,
                conteudo TEXT NOT NULL,
                criado_em TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES usuarios (user_id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS simulados_lotes (
                user_id INTEGER PRIMARY KEY,
                tema TEXT NOT NULL,
                total_questoes INTEGER NOT NULL,
                nivel TEXT NOT NULL,
                proxima_questao INTEGER NOT NULL,
                aguardando_confirmacao INTEGER NOT NULL DEFAULT 0,
                atualizado_em TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS correcoes_redacao (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                tema TEXT NOT NULL,
                nota_total INTEGER NOT NULL,
                c1 INTEGER NOT NULL,
                c2 INTEGER NOT NULL,
                c3 INTEGER NOT NULL,
                c4 INTEGER NOT NULL,
                c5 INTEGER NOT NULL,
                criado_em TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS questoes_compartilhadas (
                questao_hash TEXT PRIMARY KEY,
                tema TEXT NOT NULL,
                tema_key TEXT NOT NULL,
                disciplina TEXT NOT NULL,
                disciplina_key TEXT NOT NULL,
                assunto TEXT NOT NULL,
                assunto_key TEXT NOT NULL,
                nivel TEXT NOT NULL,
                questao_json TEXT NOT NULL,
                criada_em TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_questoes_compartilhadas_busca
            ON questoes_compartilhadas (tema_key, nivel, criada_em)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS usuario_questoes_vistas (
                user_id INTEGER NOT NULL,
                questao_hash TEXT NOT NULL,
                vista_em TEXT NOT NULL,
                PRIMARY KEY (user_id, questao_hash),
                FOREIGN KEY (questao_hash)
                    REFERENCES questoes_compartilhadas (questao_hash)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS resumos_cache (
                assunto_key TEXT PRIMARY KEY,
                assunto TEXT NOT NULL,
                dados_json TEXT NOT NULL,
                atualizado_em TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS cache_documentos_telegram (
                chave TEXT PRIMARY KEY,
                file_id TEXT NOT NULL,
                atualizado_em TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS fila_gemini (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                tipo TEXT NOT NULL,
                status TEXT NOT NULL CHECK (
                    status IN ('pending', 'processing', 'done', 'error')
                ),
                tentativas INTEGER NOT NULL DEFAULT 0,
                erro TEXT,
                next_run_at TEXT,
                payload_json TEXT NOT NULL DEFAULT '{}',
                criado_em TEXT NOT NULL,
                atualizado_em TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_fila_gemini_status_execucao
            ON fila_gemini (status, next_run_at, criado_em)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS limites_uso_ia (
                user_id INTEGER NOT NULL,
                comando TEXT NOT NULL,
                data_uso TEXT NOT NULL,
                quantidade INTEGER NOT NULL DEFAULT 0,
                ultimo_uso TEXT,
                PRIMARY KEY (user_id, comando)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_usuario_questoes_vistas_hash
            ON usuario_questoes_vistas (questao_hash, user_id)
        """)
        _migrar_colunas(conn)
        conn.commit()


_COLUNAS_ESPERADAS = {
    "usuarios": {
        "username": "TEXT",
        "nome_telegram": "TEXT",
        "nome_cadastro": "TEXT",
        "vip_expira_em": "TEXT",
        "criado_em": "TEXT NOT NULL DEFAULT ''",
    },
    "simulados_lotes": {
        "aguardando_confirmacao": "INTEGER NOT NULL DEFAULT 0",
        "atualizado_em": "TEXT NOT NULL DEFAULT ''",
    },
    "fila_gemini": {
        "tentativas": "INTEGER NOT NULL DEFAULT 0",
        "erro": "TEXT",
        "next_run_at": "TEXT",
        "payload_json": "TEXT NOT NULL DEFAULT '{}'",
        "atualizado_em": "TEXT NOT NULL DEFAULT ''",
    },
    "limites_uso_ia": {
        "quantidade": "INTEGER NOT NULL DEFAULT 0",
        "ultimo_uso": "TEXT",
    },
}


def _migrar_colunas(conn: sqlite3.Connection) -> None:
    """Adiciona colunas que faltam em bancos criados por versões antigas."""
    for tabela, colunas in _COLUNAS_ESPERADAS.items():
        existentes = {
            linha[1] for linha in conn.execute(f"PRAGMA table_info({tabela})")
        }
        if not existentes:
            continue
        for coluna, definicao in colunas.items():
            if coluna not in existentes:
                conn.execute(
                    f"ALTER TABLE {tabela} ADD COLUMN {coluna} {definicao}"
                )


def enfileirar_tarefa_gemini(
    user_id: int | None,
    tipo: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, int]:
    agora = agora_br().isoformat()
    payload_json = json.dumps(payload or {}, ensure_ascii=False, separators=(",", ":"), default=str)
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        cursor = conn.execute(
            """
            INSERT INTO fila_gemini
                (user_id, tipo, status, tentativas, payload_json, criado_em, atualizado_em)
            VALUES (?, ?, 'pending', 0, ?, ?, ?)
            """,
            (user_id, tipo, payload_json, agora, agora),
        )
        tarefa_id = int(cursor.lastrowid)
        posicao = int(
            conn.execute(
                "SELECT COUNT(*) FROM fila_gemini WHERE status IN ('pending', 'processing')"
            ).fetchone()[0]
        )
    return tarefa_id, posicao


def iniciar_tarefa_gemini(tarefa_id: int) -> int:
    agora = agora_br().isoformat()
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        cursor = conn.execute(
            """
            UPDATE fila_gemini
            SET status = 'processing',
                tentativas = tentativas + 1,
                erro = NULL,
                next_run_at = NULL,
                atualizado_em = ?
            WHERE id = ? AND status = 'pending'
            """,
            (agora, tarefa_id),
        )
        linha = conn.execute(
            "SELECT tentativas FROM fila_gemini WHERE id = ?",
            (tarefa_id,),
        ).fetchone()
        if linha is None:
            raise ValueError(f"Tarefa Gemini {tarefa_id} não encontrada.")
        if cursor.rowcount == 0:
            # Já saiu de 'pending' (concluída/falhou/reagendada): não processar de novo.
            raise ValueError(f"Tarefa Gemini {tarefa_id} não está pendente.")
        return int(linha["tentativas"])


def reagendar_tarefa_gemini(
    tarefa_id: int,
    erro: str,
    next_run_at: datetime,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE fila_gemini
            SET status = 'pending',
                erro = ?,
                next_run_at = ?,
                atualizado_em = ?
            WHERE id = ?
            """,
            (
                (erro or "")[:1000],
                next_run_at.isoformat(),
                agora_br().isoformat(),
                tarefa_id,
            ),
        )
        if conn.total_changes == 0:
            raise ValueError(f"Tarefa Gemini {tarefa_id} não encontrada.")


def concluir_tarefa_gemini(tarefa_id: int) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE fila_gemini
            SET status = 'done', erro = NULL, next_run_at = ?, atualizado_em = ?
            WHERE id = ?
            """,
            (None, agora_br().isoformat(), tarefa_id),
        )
        if conn.total_changes == 0:
            raise ValueError(f"Tarefa Gemini {tarefa_id} não encontrada.")


def falhar_tarefa_gemini(tarefa_id: int, erro: str) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE fila_gemini
            SET status = 'error', erro = ?, next_run_at = NULL, atualizado_em = ?
            WHERE id = ?
            """,
            ((erro or "Falha sem detalhes.")[:1000], agora_br().isoformat(), tarefa_id),
        )
        if conn.total_changes == 0:
            raise ValueError(f"Tarefa Gemini {tarefa_id} não encontrada.")


def encerrar_tarefas_gemini_interrompidas() -> int:
    agora = agora_br().isoformat()
    with get_conn() as conn:
        cursor = conn.execute(
            """
            UPDATE fila_gemini
            SET status = 'error',
                erro = 'Processamento interrompido pelo encerramento do bot.',
                next_run_at = NULL,
                atualizado_em = ?
            WHERE status IN ('pending', 'processing')
            """,
            (agora,),
        )
        return cursor.rowcount


def obter_tarefa_gemini(tarefa_id: int) -> dict[str, Any] | None:
    with get_conn() as conn:
        linha = conn.execute(
            """
            SELECT id, user_id, tipo, status, tentativas, erro, next_run_at,
                   payload_json, criado_em, atualizado_em
            FROM fila_gemini WHERE id = ?
            """,
            (tarefa_id,),
        ).fetchone()
    if linha is None:
        return None
    tarefa = dict(linha)
    try:
        tarefa["payload"] = json.loads(tarefa.pop("payload_json") or "{}")
    except (TypeError, ValueError):
        tarefa["payload"] = {}
    if not isinstance(tarefa["payload"], dict):
        tarefa["payload"] = {}
    return tarefa


def registrar_uso_pesado(
    user_id: int,
    comando: str,
    cooldown_segundos: int,
    limite_diario: int,
    agora: datetime | None = None,
) -> tuple[bool, str | None, int, int]:
    if user_id <= 0 or not comando.strip():
        raise ValueError("Usuário e comando são obrigatórios para aplicar limites.")
    if cooldown_segundos < 0 or limite_diario < 1:
        raise ValueError("Cooldown e limite diário precisam ser valores válidos.")
    momento = agora or agora_br()
    if momento.tzinfo is None:
        momento = momento.replace(tzinfo=BR_TZ)
    data_uso = momento.astimezone(BR_TZ).date()
    momento = momento.astimezone(BR_TZ)

    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        linha = conn.execute(
            """
            SELECT data_uso, quantidade, ultimo_uso
            FROM limites_uso_ia
            WHERE user_id = ? AND comando = ?
            """,
            (user_id, comando),
        ).fetchone()
        quantidade_atual = (
            int(linha["quantidade"])
            if linha is not None and linha["data_uso"] == data_uso.isoformat()
            else 0
        )
        if quantidade_atual >= limite_diario:
            amanha = datetime.combine(data_uso + timedelta(days=1), datetime.min.time(), BR_TZ)
            segundos_ate_reset = max(1, math.ceil((amanha - momento).total_seconds()))
            return False, "limite_diario", segundos_ate_reset, 0

        if linha is not None and linha["ultimo_uso"] and cooldown_segundos:
            try:
                ultimo_uso = datetime.fromisoformat(linha["ultimo_uso"])
            except (TypeError, ValueError):
                ultimo_uso = None
            if ultimo_uso is not None and ultimo_uso.tzinfo is None:
                ultimo_uso = ultimo_uso.replace(tzinfo=BR_TZ)
            restante = (
                cooldown_segundos - (momento - ultimo_uso).total_seconds()
                if ultimo_uso is not None
                else 0
            )
            if restante > 0:
                return (
                    False,
                    "cooldown",
                    max(1, math.ceil(restante)),
                    limite_diario - quantidade_atual,
                )

        quantidade_nova = quantidade_atual + 1
        conn.execute(
            """
            INSERT INTO limites_uso_ia
                (user_id, comando, data_uso, quantidade, ultimo_uso)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id, comando) DO UPDATE SET
                data_uso = excluded.data_uso,
                quantidade = excluded.quantidade,
                ultimo_uso = excluded.ultimo_uso
            """,
            (
                user_id,
                comando,
                data_uso.isoformat(),
                quantidade_nova,
                momento.isoformat(),
            ),
        )
    return True, None, 0, max(0, limite_diario - quantidade_nova)


def estornar_uso_pesado(
    user_id: int,
    comando: str,
    agora: datetime | None = None,
) -> bool:
    """Devolve 1 uso do limite diário quando o pedido falhou sem entregar nada.

    O cooldown só é limpo se a quantidade zerar; assim quem já teve um pedido
    entregue hoje não ganha um atalho para furar o intervalo entre pedidos.
    """
    momento = agora or agora_br()
    if momento.tzinfo is None:
        momento = momento.replace(tzinfo=BR_TZ)
    data_uso = momento.astimezone(BR_TZ).date().isoformat()
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        linha = conn.execute(
            """
            SELECT data_uso, quantidade, ultimo_uso
            FROM limites_uso_ia
            WHERE user_id = ? AND comando = ?
            """,
            (user_id, comando),
        ).fetchone()
        if (
            linha is None
            or linha["data_uso"] != data_uso
            or int(linha["quantidade"]) <= 0
        ):
            return False
        nova_quantidade = int(linha["quantidade"]) - 1
        conn.execute(
            """
            UPDATE limites_uso_ia
            SET quantidade = ?, ultimo_uso = ?
            WHERE user_id = ? AND comando = ?
            """,
            (
                nova_quantidade,
                None if nova_quantidade == 0 else linha["ultimo_uso"],
                user_id,
                comando,
            ),
        )
        conn.commit()
    return True


def buscar_resumo_cache(assunto: str) -> dict[str, Any] | None:
    # Mesma truncagem do salvar; sem isso assunto longo nunca acerta o cache.
    assunto_key = _chave_busca_questao(" ".join((assunto or "").split())[:300])
    if not assunto_key:
        return None
    with get_conn() as conn:
        linha = conn.execute(
            "SELECT dados_json FROM resumos_cache WHERE assunto_key = ?",
            (assunto_key,),
        ).fetchone()
    if linha is None:
        return None
    try:
        dados = json.loads(linha["dados_json"])
    except (TypeError, ValueError):
        dados = None
    subtopicos = dados.get("subtopicos") if isinstance(dados, dict) else None
    subtopicos_validos = (
        [
            item
            for item in subtopicos
            if isinstance(item, dict)
            and str(item.get("subtitulo") or "").strip()
            and str(item.get("conteudo") or "").strip()
        ]
        if isinstance(subtopicos, list)
        else []
    )
    resposta_direta_raw = (
        dados.get("resposta_direta") if isinstance(dados, dict) else ""
    )
    resposta_direta = str(resposta_direta_raw or "").strip()
    valido = len(resposta_direta) >= 80 and 4 <= len(subtopicos_validos) <= 6
    if not valido:
        # Cache corrompido/incompleto não pode travar o assunto para sempre.
        with get_conn() as conn:
            conn.execute(
                "DELETE FROM resumos_cache WHERE assunto_key = ?", (assunto_key,)
            )
            conn.commit()
        return None
    return dados


def salvar_resumo_cache(assunto: str, dados: dict[str, Any]) -> None:
    assunto_limpo = " ".join((assunto or "").split())[:300]
    assunto_key = _chave_busca_questao(assunto_limpo)
    if not assunto_key or not isinstance(dados, dict):
        raise ValueError("Assunto e dados válidos são necessários para salvar o resumo.")
    dados_json = json.dumps(dados, ensure_ascii=False, separators=(",", ":"))
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO resumos_cache (assunto_key, assunto, dados_json, atualizado_em)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(assunto_key) DO UPDATE SET
                assunto = excluded.assunto,
                dados_json = excluded.dados_json,
                atualizado_em = excluded.atualizado_em
            """,
            (assunto_key, assunto_limpo, dados_json, agora_br().isoformat()),
        )
        conn.commit()


def obter_id_documento_telegram(chave: str) -> str | None:
    chave_limpa = " ".join((chave or "").split())
    if not chave_limpa:
        return None
    with get_conn() as conn:
        linha = conn.execute(
            "SELECT file_id FROM cache_documentos_telegram WHERE chave = ?",
            (chave_limpa,),
        ).fetchone()
    return str(linha["file_id"]) if linha is not None else None


def salvar_id_documento_telegram(chave: str, file_id: str) -> None:
    chave_limpa = " ".join((chave or "").split())
    file_id_limpo = (file_id or "").strip()
    if not chave_limpa or not file_id_limpo:
        raise ValueError("A chave do documento e o file_id do Telegram são obrigatórios.")
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO cache_documentos_telegram (chave, file_id, atualizado_em)
            VALUES (?, ?, ?)
            ON CONFLICT(chave) DO UPDATE SET
                file_id = excluded.file_id,
                atualizado_em = excluded.atualizado_em
            """,
            (chave_limpa, file_id_limpo, agora_br().isoformat()),
        )
        conn.commit()


def remover_id_documento_telegram(chave: str) -> None:
    chave_limpa = " ".join((chave or "").split())
    if not chave_limpa:
        return
    with get_conn() as conn:
        conn.execute(
            "DELETE FROM cache_documentos_telegram WHERE chave = ?",
            (chave_limpa,),
        )
        conn.commit()


def _chave_busca_questao(texto: str | None) -> str:
    normalizado = unicodedata.normalize("NFKD", texto or "").casefold()
    sem_acento = "".join(
        caractere
        for caractere in normalizado
        if not unicodedata.combining(caractere)
    )
    return re.sub(r"[^a-z0-9]+", " ", sem_acento).strip()


def salvar_questoes_compartilhadas(
    tema: str,
    questoes: list[dict[str, Any]],
    hashes: list[str],
) -> None:
    if len(questoes) != len(hashes):
        raise ValueError("Cada questão compartilhada precisa ter exatamente um hash.")
    now = agora_br().isoformat()
    tema_limpo = " ".join((tema or "").split())[:200] or "ENEM"
    tema_key = _chave_busca_questao(tema_limpo)
    linhas = []
    for questao, questao_hash in zip(questoes, hashes):
        if not isinstance(questao, dict) or not str(questao_hash or "").strip():
            continue
        disciplina = " ".join(str(questao.get("disciplina") or "Geral").split())[:120]
        assunto = " ".join(str(questao.get("assunto") or tema_limpo).split())[:200]
        nivel = " ".join(str(questao.get("nivel") or "Misto").split())[:40]
        linhas.append(
            (
                questao_hash,
                tema_limpo,
                tema_key,
                disciplina,
                _chave_busca_questao(disciplina),
                assunto,
                _chave_busca_questao(assunto),
                nivel,
                json.dumps(questao, ensure_ascii=False, separators=(",", ":")),
                now,
            )
        )
    if not linhas:
        return
    with get_conn() as conn:
        conn.executemany(
            """
            INSERT OR IGNORE INTO questoes_compartilhadas
                (questao_hash, tema, tema_key, disciplina, disciplina_key,
                 assunto, assunto_key, nivel, questao_json, criada_em)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            linhas,
        )
        conn.commit()


def buscar_questoes_compartilhadas(
    user_id: int,
    tema: str,
    nivel: str,
    limite: int,
    hashes_excluir: list[str] | None = None,
    incluir_outras_areas: bool = False,
) -> list[tuple[str, dict[str, Any]]]:
    if isinstance(limite, bool):
        return []
    try:
        limite_seguro = max(0, min(int(limite), 90))
    except (TypeError, ValueError):
        return []
    if limite_seguro == 0:
        return []

    parametros: list[Any] = [user_id]
    condicoes = [
        """
        NOT EXISTS (
            SELECT 1
            FROM usuario_questoes_vistas vistas
            WHERE vistas.user_id = ?
              AND vistas.questao_hash = questoes_compartilhadas.questao_hash
        )
        """
    ]
    if not incluir_outras_areas:
        # Mesma truncagem do salvar_questoes_compartilhadas.
        tema_key = _chave_busca_questao(" ".join((tema or "").split())[:200])
        if not tema_key:
            return []
        condicoes.append(
            """
            (
                tema_key = ?
                OR tema_key LIKE ?
                OR ? LIKE tema_key || ' %'
                OR disciplina_key = ?
                OR assunto_key = ?
                OR assunto_key LIKE ?
                OR ? LIKE assunto_key || ' %'
            )
            """
        )
        parametros.extend(
            (
                tema_key,
                f"{tema_key} %",
                tema_key,
                tema_key,
                tema_key,
                f"{tema_key} %",
                tema_key,
            )
        )
    if nivel not in {
        "Misto",
        "Misto (Fácil, Médio e Difícil)",
    }:
        condicoes.append("nivel = ?")
        parametros.append(nivel)

    hashes = list(dict.fromkeys(hashes_excluir or []))
    if hashes:
        condicoes.append(
            f"questao_hash NOT IN ({','.join('?' for _ in hashes)})"
        )
        parametros.extend(hashes)
    parametros.append(limite_seguro)

    consulta = f"""
        SELECT questao_hash, questao_json
        FROM questoes_compartilhadas
        WHERE {' AND '.join(condicoes)}
        ORDER BY criada_em ASC, questao_hash ASC
        LIMIT ?
    """
    with get_conn() as conn:
        linhas = conn.execute(consulta, parametros).fetchall()
    resultado: list[tuple[str, dict[str, Any]]] = []
    for linha in linhas:
        try:
            questao = json.loads(linha["questao_json"])
        except (TypeError, ValueError):
            continue
        if isinstance(questao, dict):
            resultado.append((str(linha["questao_hash"]), questao))
    return resultado


def registrar_questoes_vistas(user_id: int, hashes: list[str]) -> None:
    if not hashes:
        return
    vista_em = agora_br().isoformat()
    with get_conn() as conn:
        # Só registra hashes que existem no pool (foreign_keys está ligado e a
        # questão pode não ter sido salva se o pool falhou).
        conn.executemany(
            """
            INSERT OR IGNORE INTO usuario_questoes_vistas
                (user_id, questao_hash, vista_em)
            SELECT ?, questao_hash, ?
            FROM questoes_compartilhadas
            WHERE questao_hash = ?
            """,
            [
                (user_id, vista_em, questao_hash)
                for questao_hash in dict.fromkeys(hashes)
                if str(questao_hash or "").strip()
            ],
        )
        conn.commit()


def listar_hashes_questoes_vistas(user_id: int) -> set[str]:
    with get_conn() as conn:
        linhas = conn.execute(
            """
            SELECT questao_hash
            FROM usuario_questoes_vistas
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchall()
    return {str(linha["questao_hash"]) for linha in linhas}


def garantir_usuario(user_id: int, username: str | None, nome_telegram: str | None) -> None:
    now = agora_br().isoformat()
    with get_conn() as conn:
        # Upsert atômico: SELECT+INSERT quebrava com dois /start simultâneos.
        conn.execute(
            """
            INSERT INTO usuarios
                (user_id, username, nome_telegram, nome_cadastro, vip_expira_em, criado_em)
            VALUES (?, ?, ?, NULL, NULL, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                username = COALESCE(excluded.username, usuarios.username),
                nome_telegram = CASE
                    WHEN ? IS NULL THEN usuarios.nome_telegram
                    ELSE excluded.nome_telegram
                END
            """,
            (
                user_id,
                username,
                nome_telegram or "Estudante",
                now,
                nome_telegram,
            ),
        )
        conn.commit()


def obter_nome_cadastro(user_id: int) -> str | None:
    with get_conn() as conn:
        row = conn.execute("SELECT nome_cadastro FROM usuarios WHERE user_id = ?", (user_id,)).fetchone()
        if not row:
            return None
        nome = (row["nome_cadastro"] or "").strip()
        return nome or None


def salvar_nome_cadastro(user_id: int, nome_cadastro: str) -> None:
    limpo = " ".join((nome_cadastro or "").strip().split())[:80]
    garantir_usuario(user_id, None, None)
    with get_conn() as conn:
        conn.execute("UPDATE usuarios SET nome_cadastro = ? WHERE user_id = ?", (limpo, user_id))
        conn.commit()


def ativar_vip_mensal(user_id: int, dias: int = 30) -> str:
    # Sem garantir o usuário, o UPDATE afetava 0 linhas e a função fingia ativar.
    garantir_usuario(user_id, None, None)
    agora = agora_br()
    with get_conn() as conn:
        row = conn.execute("SELECT vip_expira_em FROM usuarios WHERE user_id = ?", (user_id,)).fetchone()
        base = agora
        if row and row["vip_expira_em"]:
            try:
                exp_atual = datetime.fromisoformat(row["vip_expira_em"])
                if exp_atual.tzinfo is None:
                    exp_atual = exp_atual.replace(tzinfo=BR_TZ)
                if exp_atual > agora:
                    base = exp_atual
            except ValueError:
                pass
        nova_exp = base + timedelta(days=max(1, dias))
        conn.execute(
            "UPDATE usuarios SET vip_expira_em = ? WHERE user_id = ?",
            (nova_exp.isoformat(), user_id),
        )
        conn.commit()
    return nova_exp.strftime("%d/%m/%Y")


def obter_status_vip(user_id: int) -> dict[str, Any]:
    agora = agora_br()
    with get_conn() as conn:
        row = conn.execute("SELECT vip_expira_em FROM usuarios WHERE user_id = ?", (user_id,)).fetchone()
        if not row or not row["vip_expira_em"]:
            return {"ativo": False, "expira_str": None}
        try:
            exp = datetime.fromisoformat(row["vip_expira_em"])
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=BR_TZ)
        except ValueError:
            return {"ativo": False, "expira_str": None}
        return {"ativo": exp > agora, "expira_str": exp.strftime("%d/%m/%Y")}


def salvar_material(user_id: int, tipo: str, titulo: str, conteudo: str) -> int:
    now = agora_br().strftime("%d/%m %H:%M")
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO materiais (user_id, tipo, titulo, conteudo, criado_em) VALUES (?, ?, ?, ?, ?)",
            (user_id, tipo, titulo[:100], conteudo, now),
        )
        conn.commit()
        return int(cur.lastrowid)


def listar_materiais(user_id: int, limite: int = 15) -> list[sqlite3.Row]:
    try:
        limite = max(1, min(int(limite), 100))
    except (TypeError, ValueError):
        limite = 15
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, tipo, titulo, criado_em FROM materiais WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limite),
        ).fetchall()
        return list(rows)


def obter_material(user_id: int, material_id: int) -> sqlite3.Row | None:
    with get_conn() as conn:
        return conn.execute(
            "SELECT id, tipo, titulo, conteudo, criado_em FROM materiais WHERE user_id = ? AND id = ?",
            (user_id, material_id),
        ).fetchone()


def salvar_estado_simulado_lote(
    user_id: int,
    tema: str,
    total_questoes: int,
    nivel: str,
    proxima_questao: int,
    aguardando_confirmacao: bool,
) -> None:
    now = agora_br().isoformat()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO simulados_lotes
                (user_id, tema, total_questoes, nivel, proxima_questao, aguardando_confirmacao, atualizado_em)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                tema = excluded.tema,
                total_questoes = excluded.total_questoes,
                nivel = excluded.nivel,
                proxima_questao = excluded.proxima_questao,
                aguardando_confirmacao = excluded.aguardando_confirmacao,
                atualizado_em = excluded.atualizado_em
            """,
            (user_id, tema, total_questoes, nivel, proxima_questao, 1 if aguardando_confirmacao else 0, now),
        )
        conn.commit()


def obter_estado_simulado_lote(user_id: int) -> sqlite3.Row | None:
    with get_conn() as conn:
        return conn.execute("SELECT * FROM simulados_lotes WHERE user_id = ?", (user_id,)).fetchone()


def limpar_estado_simulado_lote(user_id: int) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM simulados_lotes WHERE user_id = ?", (user_id,))
        conn.commit()


def registrar_correcao_redacao(user_id: int, tema: str, nota_total: int, notas_comp: list[int]) -> None:
    now = agora_br().isoformat()

    def _nota(valor: Any, teto: int) -> int:
        try:
            return max(0, min(teto, int(valor)))
        except (TypeError, ValueError):
            return 0

    nota_total = _nota(nota_total, 1000)
    c = [_nota(valor, 200) for valor in (list(notas_comp or []) + [0, 0, 0, 0, 0])[:5]]
    tema = str(tema or "Redação ENEM")
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO correcoes_redacao
                (user_id, tema, nota_total, c1, c2, c3, c4, c5, criado_em)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, tema[:200], nota_total, c[0], c[1], c[2], c[3], c[4], now),
        )
        conn.commit()