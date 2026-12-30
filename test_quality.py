from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import bot
import database
import simulado_pdf
from ai_service import (
    AIServiceError,
    ErroProvedorAI,
    FilaSobrecargaGemini,
    categoria_gemini,
    regras_categoria_gemini,
    _calibrar_correcao_redacao,
    _extrair_json_obj,
    _instrucao_correcao_questoes,
    _instrucao_redacao_2026_json,
    _validar_correcao_questoes,
    corrigir_redacao_estruturada_texto,
    corrigir_questoes_estruturadas_texto,
    erro_provedor_repetivel,
    _gerar_com_retry,
    gerar_resumo_aprofundado_subtopicos,
    gerar_proposta_redacao_com_dados_reais,
    mensagem_erro_provedor,
    _validar_proposta_redacao,
)
from simulado_pdf import (
    SimuladoError,
    _cota_misto_para_lote,
    _extrair_json,
    _gerar_questoes_total,
    _montar_pdf_prova_bytes,
    _normalizar_questao,
    _hash_questao,
    _limpar_texto_resumo,
    _solicitar_lote_questoes_ia,
    _config_geracao_questoes,
    gerar_simulado_pdf,
    montar_pdf_correcao_redacao,
    montar_pdf_correcao_questoes,
    montar_pdf_proposta_redacao_de_dados,
    montar_pdf_resumo_de_dados,
    validar_quantidade_simulado,
)


def questao_base():
    return {
        "disciplina": "Matemática",
        "assunto": "Proporção",
        "habilidade": "Interpretar dados e relacionar grandezas em uma situação aplicada.",
        "raciocinio_central": (
            "Comparar os valores medidos, identificar a relação entre as grandezas e "
            "aplicar essa relação ao cenário solicitado."
        ),
        "texto_apoio": (
            "Uma cooperativa agrícola comparou dois métodos de irrigação em parcelas "
            "de igual área. Durante uma semana, o sistema A consumiu 420 litros por dia "
            "e produziu 28 kg de hortaliças; o sistema B utilizou 280 litros e obteve "
            "18 kg. Para ampliar a técnica, a equipe compara o consumo de água por "
            "quilograma produzido em cada sistema. O relatório registra que os dois "
            "métodos funcionaram durante o mesmo período e em parcelas de área igual, "
            "com a chuva excluída das medições para que o consumo observado viesse "
            "apenas da irrigação. Antes da coleta, os medidores foram calibrados, e "
            "a produção foi pesada após o mesmo intervalo de armazenamento. Na etapa "
            "seguinte, a cooperativa pretende comparar a eficiência hídrica dos "
            "sistemas pela razão entre litros consumidos e quilogramas colhidos, "
            "sem confundir o volume utilizado com a quantidade produzida."
        ),
        "comando": (
            "Qual é o consumo de água por quilograma produzido no sistema A?"
        ),
        "alternativas": {
            "A": "10 litros por quilograma.",
            "B": "15 litros por quilograma.",
            "C": "18 litros por quilograma.",
            "D": "20 litros por quilograma.",
            "E": "28 litros por quilograma.",
        },
        "gabarito": "B",
        "comentario": (
            "No sistema A, divide-se o consumo de 420 litros pelos 28 quilogramas "
            "produzidos, obtendo 15 litros por quilograma. A alternativa B apresenta "
            "essa razão; as demais confundem consumo, produção ou dados do sistema B."
        ),
    }


class CronogramasProntosTests(unittest.IsolatedAsyncioTestCase):
    def test_catalog_contains_all_24_local_pdfs(self):
        catalogo = bot.CATALOGO_CRONOGRAMAS_PRONTOS

        self.assertEqual(len(catalogo), 24)
        self.assertEqual(len(set(catalogo.values())), 24)
        for caminho in catalogo.values():
            with self.subTest(caminho=caminho):
                self.assertTrue(caminho.is_file())

    async def test_selected_preset_is_sent_without_calling_gemini(self):
        rotulo = "1 mês completo"
        mensagem = SimpleNamespace(
            text=rotulo,
            chat=SimpleNamespace(send_action=AsyncMock()),
            reply_document=AsyncMock(),
            reply_text=AsyncMock(),
        )
        update = SimpleNamespace(message=mensagem)
        context = SimpleNamespace(user_data={})

        with patch.object(
            bot.FILA_GEMINI,
            "executar",
            new_callable=AsyncMock,
        ) as executar:
            estado = await bot.crono_receber_periodo(update, context)

        self.assertEqual(estado, bot.AGUARDANDO_OPCAO_MENU)
        mensagem.reply_document.assert_awaited_once()
        executar.assert_not_awaited()
        enviado = mensagem.reply_document.await_args.kwargs["document"]
        self.assertEqual(
            enviado.filename,
            bot.CATALOGO_CRONOGRAMAS_PRONTOS[rotulo.casefold()].name,
        )


class MonitoramentoTests(unittest.IsolatedAsyncioTestCase):
    async def test_status_monitor_logs_and_waits_ten_seconds(self):
        with (
            patch("bot.logger.info") as log_status,
            patch("bot.asyncio.sleep", new_callable=AsyncMock) as aguardar,
        ):
            aguardar.side_effect = asyncio.CancelledError
            with self.assertRaises(asyncio.CancelledError):
                await bot._monitorar_status_periodico()

        log_status.assert_called_once()
        self.assertIn("Status do bot", log_status.call_args.args[0])
        aguardar.assert_awaited_once_with(10)


class RedacaoTests(unittest.TestCase):
    def test_redaction_prompt_calibrates_high_scores_and_explains_competencies(self):
        prompt = _instrucao_redacao_2026_json()

        self.assertIn("200 exige domínio consistente e completo", prompt)
        self.assertIn("Uma nota total 1000 só é justificável", prompt)
        self.assertIn("lacuna_principal", prompt)
        self.assertIn("acao_prioritaria", prompt)

    def test_scores_follow_competency_codes_and_total_is_recomputed(self):
        dados = _calibrar_correcao_redacao(
            {
                "competencias": [
                    {
                        "codigo": codigo,
                        "nota": nota,
                        "ponto_forte": f"Ponto forte de {codigo}.",
                        "lacuna_principal": f"Lacuna de {codigo}.",
                        "acao_prioritaria": f"Ação para {codigo}.",
                        "evidencias_textuais": ["A leitura amplia o acesso à informação."],
                    }
                    for codigo, nota in (("C5", "200/200"), ("C4", 160), ("C3", 120), ("C2", 80), ("C1", 40))
                ],
                "nota_total": 999,
            },
            texto_aluno="A leitura amplia o acesso à informação.",
        )
        self.assertEqual([item["nota"] for item in dados["competencias"]], [40, 80, 120, 160, 200])
        self.assertEqual(dados["nota_total"], 600)
        self.assertEqual(dados["competencias"][0]["ponto_forte"], "Ponto forte de C1.")
        self.assertEqual(dados["competencias"][0]["lacuna_principal"], "Lacuna de C1.")

    def test_redaction_report_renders_literal_evidence_safely(self):
        dados = {
            "tema_informado": "Acesso à leitura",
            "competencias": [
                {
                    "codigo": f"C{indice}",
                    "nome": f"Competência {indice}",
                    "nota": 160,
                    "justificativa": "Análise com <marcação> HTML.",
                    "evidencias_textuais": ["A leitura amplia o acesso."],
                }
                for indice in range(1, 6)
            ],
            "diagnostico_geral": "Aprimore a relação entre tese e proposta.",
        }
        pdf, resumo = montar_pdf_correcao_redacao(dados)
        self.assertTrue(pdf.getvalue().startswith(b"%PDF"))
        self.assertIn("800/1000", resumo)

    def test_redaction_grade_marks_nearest_band_and_repeats_long_table_headers(self):
        dados = {
            "competencias": [
                {
                    "codigo": f"C{indice}",
                    "nome": f"Competência {indice}",
                    "nota": 101,
                    "justificativa": "A avaliação identifica evidências e orienta uma revisão objetiva.",
                }
                for indice in range(1, 6)
            ],
            "tabela_diagnostico": [
                {
                    "onde_ocorre": "Desenvolvimento",
                    "por_que_erro": "A justificativa não conecta evidência e tese.",
                    "como_melhorar": "Explique a relação entre o dado e o argumento.",
                    "por_que_melhora": "A conexão torna explícita a sustentação da tese.",
                }
            ],
            "repertorios_recomendados": [
                {
                    "repertorio_citado_aluno": "Referência citada",
                    "repertorio_melhor": "Estudo específico",
                    "por_que_e_melhor": "Aplica-se diretamente ao recorte.",
                    "onde_encaixar": "No argumento sobre acesso desigual.",
                }
            ],
        }
        tabelas = []
        tabela_real = simulado_pdf.Table
        page_break_real = simulado_pdf.PageBreak

        def registrar_tabela(dados_tabela, *args, **kwargs):
            tabelas.append((dados_tabela, kwargs))
            return tabela_real(dados_tabela, *args, **kwargs)

        with (
            patch("simulado_pdf.Table", side_effect=registrar_tabela),
            patch("simulado_pdf.PageBreak", wraps=page_break_real) as quebras_pagina,
        ):
            pdf, _ = montar_pdf_correcao_redacao(dados)

        self.assertTrue(pdf.getvalue().startswith(b"%PDF"))
        self.assertEqual(len(tabelas), 4)
        self.assertGreaterEqual(quebras_pagina.call_count, 3)
        for linha in tabelas[0][0][1:]:
            marcadas = [celula for celula in linha[1:7] if "■" in celula.text]
            self.assertEqual(len(marcadas), 1)
        self.assertEqual([kwargs.get("repeatRows") for _, kwargs in tabelas], [1, 1, 1, 1])

    def test_redacao_rejects_evidence_not_present_in_the_student_text(self):
        dados = {
            "competencias": [
                {
                    "codigo": f"C{indice}",
                    "nota": 120,
                    "evidencias_textuais": ["Trecho que não existe."],
                }
                for indice in range(1, 6)
            ]
        }
        with self.assertRaises(AIServiceError):
            _calibrar_correcao_redacao(dados, texto_aluno="A redação real tem outra formulação.")

    def test_evidence_validation_tolerates_accents_case_and_punctuation(self):
        essay = "A participação cidadã amplia o acesso à informação pública."
        dados = {
            "competencias": [
                {
                    "codigo": f"C{indice}",
                    "nota": 120,
                    "evidencias_textuais": [
                        "A PARTICIPACAO cidadã, amplia o acesso à informação pública"
                    ],
                }
                for indice in range(1, 6)
            ]
        }

        corrigida = _calibrar_correcao_redacao(dados, texto_aluno=essay)

        self.assertEqual(len(corrigida["competencias"]), 5)

    def test_evidence_validation_still_requires_a_contiguous_quote(self):
        dados = {
            "competencias": [
                {
                    "codigo": f"C{indice}",
                    "nota": 120,
                    "evidencias_textuais": ["A leitura pública fortalece"],
                }
                for indice in range(1, 6)
            ]
        }
        essay = "A leitura amplia o acesso público e fortalece a participação cidadã."

        with self.assertRaisesRegex(AIServiceError, "não aparece literalmente"):
            _calibrar_correcao_redacao(dados, texto_aluno=essay)

    def test_text_correction_retries_when_evidence_is_not_literal(self):
        essay = "A leitura amplia o acesso à informação e fortalece a participação cidadã. " * 2
        invalid = {
            "competencias": [
                {
                    "codigo": f"C{indice}",
                    "nota": 120,
                    "evidencias_textuais": ["Citação inventada."],
                }
                for indice in range(1, 6)
            ]
        }
        valid = {
            "competencias": [
                {
                    "codigo": f"C{indice}",
                    "nota": 120,
                    "evidencias_textuais": ["A leitura amplia o acesso à informação"],
                }
                for indice in range(1, 6)
            ]
        }
        with patch(
            "ai_service._gerar_com_retry",
            side_effect=[json.dumps(invalid), json.dumps(valid)],
        ) as gerar:
            dados = corrigir_redacao_estruturada_texto(essay, "Acesso à leitura")

        self.assertEqual(gerar.call_count, 2)
        self.assertEqual(dados["nota_total"], 600)

    def test_text_correction_explains_the_evidence_failure_after_bounded_retries(self):
        essay = "A leitura amplia o acesso à informação e fortalece a participação cidadã. " * 2
        invalid = {
            "competencias": [
                {
                    "codigo": f"C{indice}",
                    "nota": 120,
                    "evidencias_textuais": ["Uma frase que não está no texto."],
                }
                for indice in range(1, 6)
            ]
        }
        with (
            patch(
                "ai_service._gerar_com_retry",
                side_effect=[json.dumps(invalid)] * 3,
            ) as gerar,
            self.assertRaisesRegex(
                AIServiceError,
                "Último motivo: A evidência textual de C1 falhou",
            ),
        ):
            corrigir_redacao_estruturada_texto(essay)

        self.assertEqual(gerar.call_count, 3)

    def test_incomplete_motivators_are_rejected(self):
        with self.assertRaises(AIServiceError):
            _validar_proposta_redacao(
                {
                    "frase_tematica": "Tema",
                    "textos_motivadores": [{"titulo": "Só o título", "fonte_ou_base": "Fonte"}],
                }
            )

    def test_proposal_pdf_requires_three_full_motivators(self):
        content = "Texto motivador contextualizado. " * 12
        motivadores = [
            {
                "rotulo": f"Texto {numero}",
                "titulo": f"Contexto {numero}",
                "conteudo": content,
                "fonte_ou_base": "Relatório público de referência",
                "como_usar": "Relacione o dado à causa discutida e explique sua consequência social.",
            }
            for numero in range(1, 4)
        ]
        pdf, _ = montar_pdf_proposta_redacao_de_dados(
            {"frase_tematica": "Tema", "textos_motivadores": motivadores}
        )
        self.assertTrue(pdf.getvalue().startswith(b"%PDF"))

    def test_proposal_generation_retries_until_all_motivators_are_complete(self):
        incomplete = {"frase_tematica": "Tema", "textos_motivadores": []}
        content = "Texto motivador completo e contextualizado. " * 8
        complete = {
            "frase_tematica": "Tema",
            "textos_motivadores": [
                {
                    "titulo": f"Contexto {numero}",
                    "conteudo": content,
                    "fonte_ou_base": "Relatório público de referência",
                    "como_usar": "Conecte o contexto à causa e explique sua consequência social.",
                }
                for numero in range(1, 4)
            ],
        }
        with patch(
            "ai_service._gerar_com_retry",
            side_effect=[json.dumps(incomplete), json.dumps(complete)],
        ) as gerar:
            dados = gerar_proposta_redacao_com_dados_reais("Acesso à leitura")

        self.assertEqual(gerar.call_count, 2)
        self.assertEqual(len(dados["textos_motivadores"]), 3)


class SimuladoTests(unittest.TestCase):
    def setUp(self):
        self._database_tempdir = tempfile.TemporaryDirectory()
        self._database_patch = patch(
            "database.DB_NAME",
            os.path.join(self._database_tempdir.name, "simulado-tests.db"),
        )
        self._database_patch.start()
        database.init_db()

    def tearDown(self):
        self._database_patch.stop()
        self._database_tempdir.cleanup()

    def test_mixed_level_quota_is_balanced(self):
        cotas = _cota_misto_para_lote(10)
        self.assertEqual(len(cotas), 10)
        self.assertEqual(cotas.count("Difícil"), 4)
        self.assertEqual(cotas.count("Médio"), 3)
        self.assertEqual(cotas.count("Fácil"), 3)

    def test_question_validation_requires_unique_options_and_explanation(self):
        questao = questao_base()
        self.assertGreaterEqual(len(questao["texto_apoio"]), 550)
        self.assertLessEqual(len(questao["texto_apoio"]), 1000)
        normalizada = _normalizar_questao(questao, 11, "Médio")
        self.assertEqual(normalizada["numero"], 11)
        self.assertEqual(normalizada["gabarito"], "B")
        self.assertTrue(normalizada["habilidade"])
        self.assertTrue(normalizada["raciocinio_central"])

        questao["alternativas"]["E"] = questao["alternativas"]["D"]
        with self.assertRaises(SimuladoError):
            _normalizar_questao(questao, 12, "Médio")

    def test_question_validation_rejects_repeated_filler_as_context(self):
        questao = questao_base()
        questao["texto_apoio"] = "Uma situação contextualizada apresenta dados relevantes. " * 8
        with self.assertRaisesRegex(SimuladoError, "contexto suficiente"):
            _normalizar_questao(questao, 1, "Médio")

    def test_question_validation_rejects_context_below_enem_length_target(self):
        questao = questao_base()
        questao["texto_apoio"] = (
            "Pesquisadores analisaram amostras de água de três bairros e compararam "
            "a concentração de nitratos com a distância das áreas agrícolas."
        )

        with self.assertRaisesRegex(SimuladoError, "ao menos 550 caracteres"):
            _normalizar_questao(questao, 1, "Médio")

    def test_question_validation_accepts_short_numerical_options_and_technical_context(self):
        questao = questao_base()
        questao["texto_apoio"] = (
            "Uma amostra de 10 mL foi diluída até 100 mL. A absorbância caiu de "
            "0,80 para 0,08, mantendo relação linear entre concentração e leitura. "
            "O laboratório usa essa proporcionalidade para verificar o fator aplicado "
            "antes de comparar as medições de diferentes amostras. As duas leituras "
            "foram feitas com o mesmo equipamento, após a homogeneização da solução, "
            "e o volume final foi conferido em recipiente graduado. O técnico precisa "
            "registrar quanto a amostra original foi diluída, pois essa informação "
            "será usada para corrigir resultados de outras medições feitas pelo mesmo "
            "procedimento e evitar a comparação direta de concentrações diferentes."
        )
        questao["comando"] = "Determine o fator de diluição."
        questao["alternativas"] = {
            "A": 0,
            "B": 10,
            "C": 0.8,
            "D": 100,
            "E": 0.08,
        }

        normalizada = _normalizar_questao(questao, 1, "Médio")

        self.assertEqual(normalizada["alternativas"]["A"], "0")
        self.assertEqual(normalizada["alternativas"]["B"], "10")

    def test_question_validation_rejects_context_over_1000_characters(self):
        questao = questao_base()
        questao["texto_apoio"] += " A equipe repetiu medições independentes e registrou cada etapa." * 10

        with self.assertRaisesRegex(SimuladoError, "ultrapassa 1000 caracteres"):
            _normalizar_questao(questao, 1, "Médio")

    def test_question_validation_accepts_context_at_minimum_and_maximum(self):
        questao = questao_base()
        questao["texto_apoio"] = questao["texto_apoio"][:550]
        self.assertEqual(
            len(_normalizar_questao(questao, 1, "Médio")["texto_apoio"]),
            550,
        )

        questao["texto_apoio"] = questao_base()["texto_apoio"]
        while len(questao["texto_apoio"]) < 1000:
            questao["texto_apoio"] += " A equipe registrou novas medições."
        questao["texto_apoio"] = questao["texto_apoio"][:1000]
        self.assertEqual(
            len(_normalizar_questao(questao, 1, "Médio")["texto_apoio"]),
            1000,
        )

    def test_question_hash_normalizes_accents_and_whitespace(self):
        original = questao_base()
        variante = questao_base()
        variante["texto_apoio"] = (
            "  "
            + variante["texto_apoio"].replace("água", "agua").replace("  ", " ")
            + "  "
        )
        alternativas = variante["alternativas"]
        variante["alternativas"] = {
            "A": alternativas["E"],
            "B": alternativas["D"],
            "C": alternativas["C"],
            "D": alternativas["B"],
            "E": alternativas["A"],
        }

        self.assertEqual(_hash_questao(original), _hash_questao(variante))

    def test_json_parser_repairs_invalid_backslashes_inside_strings(self):
        parsed = _extrair_json(r'{"questoes":[{"texto":"C:\questoes e \q"}]}')

        self.assertEqual(parsed["questoes"][0]["texto"], "C:\\questoes e \\q")

    def test_shared_json_parser_repairs_invalid_backslashes_and_reports_bad_json(self):
        parsed = _extrair_json_obj(r'{"texto":"C:\questoes e \q"}')

        self.assertEqual(parsed["texto"], "C:\\questoes e \\q")
        with self.assertRaisesRegex(AIServiceError, "JSON inválido"):
            _extrair_json_obj('{"texto":')

    def test_question_correction_preserves_detailed_teaching_feedback(self):
        dados = _validar_correcao_questoes(
            {
                "questoes": [
                    {
                        "numero": 3,
                        "questao_resumida": "Uma questão com dados para comparar.",
                        "resposta_aluno": "B",
                        "resposta_correta": "C",
                        "topico": "Porcentagem",
                        "habilidade": "Interpretar uma variação percentual em contexto.",
                        "analise_resposta": "A alternativa escolhida usa o valor final como base, não o inicial.",
                        "passos_resolucao": [f"Etapa de cálculo {indice}." for indice in range(6)],
                        "resolucao": (
                            "Identifique a base inicial, subtraia o valor final para encontrar "
                            "a diferença e divida esse resultado pela base. Multiplique por 100 "
                            "para expressar a variação percentual e confronte a unidade com as alternativas."
                        ),
                        "acao_estudo": "Refaça exercícios que distinguem valor inicial e valor final.",
                    }
                ]
            }
        )

        item = dados["questoes"][0]
        self.assertEqual(item["acertou"], False)
        self.assertEqual(len(item["passos_resolucao"]), 5)
        self.assertIn("valor final", item["analise_resposta"])
        self.assertIn("distinguem", item["acao_estudo"])

    def test_question_correction_rejects_a_short_explanation(self):
        with self.assertRaisesRegex(AIServiceError, "Não consegui identificar questões"):
            _validar_correcao_questoes(
                {
                    "questoes": [
                        {
                            "resposta_aluno": "A",
                            "resposta_correta": "B",
                            "resolucao": "A alternativa B está correta.",
                        }
                    ]
                }
            )

    def test_question_correction_prompt_requires_steps_and_error_analysis(self):
        prompt = _instrucao_correcao_questoes()

        self.assertIn("3 a 5 passos_resolucao", prompt)
        self.assertIn("analise_resposta", prompt)
        self.assertIn("acao_estudo", prompt)
        self.assertIn("mínimo de", prompt)
        self.assertIn("100 caracteres", prompt)

    def test_question_generation_requests_structured_json_and_enough_tokens(self):
        config = _config_geracao_questoes()

        self.assertEqual(config.response_mime_type, "application/json")
        self.assertEqual(config.max_output_tokens, 16384)
        self.assertIn("questoes", config.response_schema["properties"])

    def test_question_prompt_requires_long_enem_style_context(self):
        prompts = []

        class FakeModels:
            def generate_content(self, **kwargs):
                prompts.append(kwargs["contents"])
                return SimpleNamespace(text=json.dumps({"questoes": [questao_base()]}))

        with (
            patch(
                "simulado_pdf._obter_cliente_genai",
                return_value=SimpleNamespace(models=FakeModels()),
            ),
            patch("simulado_pdf.obter_modelos_disponiveis", return_value=["fake-model"]),
        ):
            _solicitar_lote_questoes_ia("Matemática", 1, 1, "Médio")

        self.assertIn("550 a 1000 caracteres", prompts[0])
        self.assertIn("nunca menos de 550", prompts[0])
        self.assertIn("4 a 7 frases", prompts[0])
        self.assertIn("em até 20 linhas", prompts[0])

    def test_legacy_short_cached_questions_do_not_bypass_gemini_queue(self):
        questao_curta = questao_base()
        questao_curta["texto_apoio"] = (
            "Uma irrigação usa 420 litros e outra usa 280 litros por dia."
        )
        hash_questao = _hash_questao(questao_curta)
        database.salvar_questoes_compartilhadas(
            "Matemática",
            [questao_curta],
            [hash_questao],
        )

        disponivel = simulado_pdf.questoes_compartilhadas_disponiveis(
            345,
            "Matemática",
            "Médio",
            1,
        )

        self.assertFalse(disponivel)

    def test_pdf_keeps_question_number_from_the_batch_offset(self):
        questao = _normalizar_questao(questao_base(), 11, "Médio")
        prova, gabaritos = _montar_pdf_prova_bytes([questao], "Matemática", "Médio")
        self.assertTrue(prova.getvalue().startswith(b"%PDF"))
        self.assertEqual(gabaritos[0]["q_rotulo"], "Q11")
        self.assertIn("raciocinio_central", gabaritos[0])

    def test_question_generator_retries_malformed_count_and_numbers_from_offset(self):
        question = questao_base()

        class FakeModels:
            def __init__(self):
                self.prompts = []
                self.responses = [
                    SimpleNamespace(text='{"questoes":[}'),
                    SimpleNamespace(text=json.dumps({"questoes": [question]})),
                ]

            def generate_content(self, **kwargs):
                self.prompts.append(kwargs["contents"])
                return self.responses.pop(0)

        fake_models = FakeModels()
        fake_client = SimpleNamespace(models=fake_models)
        with (
            patch("simulado_pdf._obter_cliente_genai", return_value=fake_client),
            patch("simulado_pdf.obter_modelos_disponiveis", return_value=["fake-model"]),
        ):
            questoes = _solicitar_lote_questoes_ia("Matemática", 1, 11, "Misto")

        self.assertEqual(len(questoes), 1)
        self.assertEqual(questoes[0]["numero"], 11)
        self.assertEqual(questoes[0]["nivel"], "Difícil")
        self.assertEqual(len(fake_models.prompts), 2)
        self.assertIn("A resposta anterior falhou na validação", fake_models.prompts[1])

    def test_question_generator_tries_fallback_after_repeated_invalid_json(self):
        chamadas = []

        class FakeModels:
            def generate_content(self, model, **kwargs):
                chamadas.append((model, kwargs["contents"]))
                if model == "primary-model":
                    return SimpleNamespace(text='{"questoes":[}')
                return SimpleNamespace(text=json.dumps({"questoes": [questao_base()]}))

        cliente = SimpleNamespace(models=FakeModels())
        with (
            patch("simulado_pdf._obter_cliente_genai", return_value=cliente),
            patch(
                "simulado_pdf.obter_modelos_disponiveis",
                return_value=["primary-model", "fallback-model"],
            ),
        ):
            questoes = _solicitar_lote_questoes_ia("Matemática", 1, 1, "Médio")

        self.assertEqual(len(questoes), 1)
        self.assertEqual([modelo for modelo, _ in chamadas], [
            "primary-model",
            "primary-model",
            "fallback-model",
        ])
        self.assertNotIn("JSON anterior está inválido", chamadas[-1][1])

    def test_question_batches_keep_continuous_numbering_and_send_context(self):
        chamadas = []

        def gerar_lote(_tema, quantidade, inicio, _nivel, contextos_anteriores=None):
            chamadas.append((inicio, contextos_anteriores or [], quantidade))
            resultado = []
            for indice in range(quantidade):
                numero = inicio + indice
                questao = questao_base()
                questao["assunto"] = f"Tópico {numero}"
                questao["texto_apoio"] = (
                    f"Contexto exclusivo {numero}: " + questao["texto_apoio"]
                )
                resultado.append(_normalizar_questao(questao, numero, "Médio"))
            return resultado

        with patch("simulado_pdf._solicitar_lote_questoes_ia", side_effect=gerar_lote):
            questoes = _gerar_questoes_total("Matemática", 27, "Misto")

        self.assertEqual([item["numero"] for item in questoes], list(range(1, 28)))
        self.assertEqual([inicio for inicio, _, _ in chamadas], [1, 11, 21])
        self.assertEqual([quantidade for _, _, quantidade in chamadas], [11, 11, 8])
        self.assertTrue(chamadas[1][1])

    def test_shared_pool_reuses_questions_across_users_but_never_repeats_for_one_user(self):
        with tempfile.TemporaryDirectory() as pasta:
            caminho_db = os.path.join(pasta, "questoes.db")
            with patch("database.DB_NAME", caminho_db):
                database.init_db()
                questao_x = questao_base()

                def gerar_x(_tema, _qtd, inicio, _nivel, **_kwargs):
                    return [_normalizar_questao(questao_x, inicio, "Médio")]

                with patch("simulado_pdf._solicitar_lote_questoes_ia", side_effect=gerar_x) as api:
                    primeiro_usuario = _gerar_questoes_total(
                        "Matemática", 1, "Médio", user_id=34
                    )
                api.assert_called_once()
                hash_x = _hash_questao(primeiro_usuario[0])

                with patch(
                    "simulado_pdf._solicitar_lote_questoes_ia",
                    side_effect=AssertionError("A API não deve ser chamada para reutilizar X."),
                ):
                    segundo_usuario = _gerar_questoes_total(
                        "Matemática", 1, "Médio", user_id=45
                    )
                self.assertEqual(_hash_questao(segundo_usuario[0]), hash_x)

                questao_y = questao_base()
                questao_y["texto_apoio"] = "Novo contexto experimental: " + questao_y["texto_apoio"]
                chamadas_34 = []

                def gerar_repetida_e_depois_y(_tema, _qtd, inicio, _nivel, **_kwargs):
                    chamadas_34.append(inicio)
                    questao = questao_x if len(chamadas_34) == 1 else questao_y
                    return [_normalizar_questao(questao, inicio, "Médio")]

                with patch(
                    "simulado_pdf._solicitar_lote_questoes_ia",
                    side_effect=gerar_repetida_e_depois_y,
                ):
                    novamente_usuario_34 = _gerar_questoes_total(
                        "Matemática", 1, "Médio", user_id=34
                    )
                self.assertEqual(len(chamadas_34), 2)
                self.assertNotEqual(_hash_questao(novamente_usuario_34[0]), hash_x)

    def test_provider_failure_uses_unseen_question_from_a_broader_pool(self):
        with tempfile.TemporaryDirectory() as pasta:
            caminho_db = os.path.join(pasta, "questoes.db")
            with patch("database.DB_NAME", caminho_db):
                database.init_db()
                dados_questao = questao_base()
                dados_questao["disciplina"] = "Biologia"
                questao = _normalizar_questao(dados_questao, 1, "Médio")
                database.salvar_questoes_compartilhadas(
                    "Biologia",
                    [questao],
                    [_hash_questao(questao)],
                )

                with patch(
                    "simulado_pdf._solicitar_lote_questoes_ia",
                    side_effect=ErroProvedorAI(RuntimeError("503 service unavailable")),
                ) as api:
                    resultado = _gerar_questoes_total(
                        "Matemática", 1, "Médio", user_id=34
                    )

                api.assert_called_once()
                self.assertEqual(_hash_questao(resultado[0]), _hash_questao(questao))
                self.assertEqual(resultado[0]["numero"], 1)

    def test_public_simulado_builder_accepts_user_and_student_name(self):
        with tempfile.TemporaryDirectory() as pasta:
            caminho_db = os.path.join(pasta, "questoes.db")
            with patch("database.DB_NAME", caminho_db):
                database.init_db()

                def gerar(_tema, _qtd, inicio, _nivel, **_kwargs):
                    return [_normalizar_questao(questao_base(), inicio, "Médio")]

                with patch("simulado_pdf._solicitar_lote_questoes_ia", side_effect=gerar):
                    prova, gabarito, resumo = gerar_simulado_pdf(
                        "Matemática",
                        1,
                        nome_aluno="Ana & B",
                        nivel_dificuldade="Médio",
                        user_id=34,
                    )

        self.assertTrue(prova.getvalue().startswith(b"%PDF"))
        self.assertTrue(gabarito.getvalue().startswith(b"%PDF"))
        self.assertIn("(1q)", resumo)

    def test_zero_questions_creates_empty_simulado_without_calling_ai(self):
        prova, gabarito, resumo = gerar_simulado_pdf("Matemática", 0)

        self.assertTrue(prova.getvalue().startswith(b"%PDF"))
        self.assertTrue(gabarito.getvalue().startswith(b"%PDF"))
        self.assertIn("(0q)", resumo)

    def test_simulado_quantity_accepts_every_integer_from_zero_through_ninety(self):
        self.assertEqual(validar_quantidade_simulado("0"), 0)
        self.assertEqual(validar_quantidade_simulado("27"), 27)
        self.assertEqual(validar_quantidade_simulado("90"), 90)
        self.assertIsNone(validar_quantidade_simulado("-1"))
        self.assertIsNone(validar_quantidade_simulado("91"))
        self.assertIsNone(validar_quantidade_simulado("10.5"))

    def test_provider_errors_are_not_all_reported_as_overload(self):
        quota_error = RuntimeError(
            "429 RESOURCE_EXHAUSTED quota exceeded for GenerateRequestsPerDayPerProject"
        )
        rate_limit_error = RuntimeError(
            "429 quota exceeded for requests per minute in free tier"
        )
        temporary_error = RuntimeError("503 service unavailable")
        auth_error = RuntimeError("403 permission denied")
        timeout_error = ErroProvedorAI(TimeoutError("request timed out"))

        self.assertFalse(erro_provedor_repetivel(quota_error))
        self.assertTrue(erro_provedor_repetivel(rate_limit_error))
        self.assertTrue(erro_provedor_repetivel(temporary_error))
        self.assertFalse(erro_provedor_repetivel(auth_error))
        self.assertTrue(erro_provedor_repetivel(timeout_error))
        self.assertIn("cota", mensagem_erro_provedor(quota_error).casefold())
        self.assertIn("chave", mensagem_erro_provedor(auth_error).casefold())

    def test_question_json_validation_error_still_reports_queue_position(self):
        fila = FilaSobrecargaGemini()
        notificacoes = []

        async def notificar(posicao, eta):
            notificacoes.append((posicao, eta))

        def gerar():
            raise SimuladoError("O Gemini devolveu questões inválidas após novas tentativas.")

        async def executar():
            return await fila.executar(gerar, on_sobrecarga=notificar)

        with self.assertRaisesRegex(SimuladoError, "questões inválidas"):
            asyncio.run(executar())
        self.assertEqual(len(notificacoes), 1)
        self.assertEqual(notificacoes[0][0], 1)
        self.assertGreater(notificacoes[0][1], 0)

    def test_gemini_queue_runs_only_up_to_its_configured_concurrency(self):
        fila = FilaSobrecargaGemini(max_concorrencia=2)
        lock = threading.Lock()
        estado = {"ativas": 0, "max_ativas": 0}

        def gerar():
            with lock:
                estado["ativas"] += 1
                estado["max_ativas"] = max(
                    estado["max_ativas"],
                    estado["ativas"],
                )
            time.sleep(0.03)
            with lock:
                estado["ativas"] -= 1
            return "pronto"

        async def executar_em_paralelo():
            return await asyncio.gather(
                *(fila.executar(gerar) for _ in range(6))
            )

        resultados = asyncio.run(executar_em_paralelo())

        self.assertEqual(resultados, ["pronto"] * 6)
        self.assertEqual(estado["max_ativas"], 2)
        self.assertEqual(fila.concluidas, 6)
        self.assertEqual(fila.ativas, 0)
        self.assertEqual(fila.pendentes, 0)

    def test_daily_quota_error_reports_queue_position_without_retrying(self):
        fila = FilaSobrecargaGemini()
        notificacoes = []
        chamadas = []

        async def notificar(posicao, eta):
            notificacoes.append((posicao, eta))

        def gerar():
            chamadas.append(True)
            raise ErroProvedorAI(RuntimeError("429 quota exceeded per day"))

        async def executar():
            return await fila.executar(gerar, on_sobrecarga=notificar)

        with self.assertRaisesRegex(ErroProvedorAI, "cota"):
            asyncio.run(executar())
        self.assertEqual(len(chamadas), 1)
        self.assertEqual(len(notificacoes), 1)
        self.assertEqual(notificacoes[0][0], 1)
        self.assertGreater(notificacoes[0][1], 0)

    def test_quota_failure_returns_specific_message_without_extra_retries(self):
        class FakeModels:
            def __init__(self):
                self.calls = 0

            def generate_content(self, **_kwargs):
                self.calls += 1
                raise RuntimeError("429 quota exceeded per day")

        fake_models = FakeModels()
        with (
            patch("simulado_pdf._obter_cliente_genai", return_value=SimpleNamespace(models=fake_models)),
            patch("simulado_pdf.obter_modelos_disponiveis", return_value=["primary-model"]),
            self.assertRaises(AIServiceError) as raised,
        ):
            _solicitar_lote_questoes_ia("Matemática", 1, 1, "Médio")

        self.assertEqual(fake_models.calls, 1)
        self.assertIn("cota", str(raised.exception).casefold())
        self.assertNotIn("sobrecarregado", str(raised.exception).casefold())

    def test_question_generation_uses_fallback_model_when_primary_is_missing(self):
        chamadas = []

        class FakeModels:
            def generate_content(self, model, **_kwargs):
                chamadas.append(model)
                if model == "missing-model":
                    raise RuntimeError("404 model not found")
                return SimpleNamespace(text=json.dumps({"questoes": [questao_base()]}))

        cliente = SimpleNamespace(models=FakeModels())
        with (
            patch("simulado_pdf._obter_cliente_genai", return_value=cliente),
            patch(
                "simulado_pdf.obter_modelos_disponiveis",
                return_value=["missing-model", "working-model"],
            ),
        ):
            questoes = _solicitar_lote_questoes_ia("Matemática", 1, 1, "Médio")

        self.assertEqual(chamadas, ["missing-model", "working-model"])
        self.assertEqual(len(questoes), 1)

    def test_question_generation_does_not_duplicate_provider_retries_inside_queue(self):
        class FakeModels:
            def __init__(self):
                self.calls = 0

            def generate_content(self, **_kwargs):
                self.calls += 1
                raise RuntimeError("503 service unavailable")

        fake_models = FakeModels()
        with (
            patch("simulado_pdf._obter_cliente_genai", return_value=SimpleNamespace(models=fake_models)),
            patch("simulado_pdf.obter_modelos_disponiveis", return_value=["primary-model"]),
        ):
            with self.assertRaises(ErroProvedorAI):
                _solicitar_lote_questoes_ia("Matemática", 1, 1, "Médio")

        self.assertEqual(fake_models.calls, 1)

    def test_missing_model_error_is_preserved_after_invalid_primary_response(self):
        class FakeModels:
            def __init__(self):
                self.calls = []

            def generate_content(self, model, **_kwargs):
                self.calls.append(model)
                if model == "primary-model":
                    return SimpleNamespace(text='{"questoes":[}')
                raise RuntimeError("404 model not found")

        fake_models = FakeModels()
        with (
            patch("simulado_pdf._obter_cliente_genai", return_value=SimpleNamespace(models=fake_models)),
            patch(
                "simulado_pdf.obter_modelos_disponiveis",
                return_value=["primary-model", "fallback-model"],
            ),
        ):
            with self.assertRaises(ErroProvedorAI) as context:
                _solicitar_lote_questoes_ia("Matemática", 1, 1, "Médio")

        self.assertEqual(fake_models.calls, ["primary-model"] * 2 + ["fallback-model"])
        self.assertEqual(context.exception.code, 404)
        self.assertIn("não foi encontrado", mensagem_erro_provedor(context.exception))

    def test_general_ai_requests_fallback_model_when_primary_is_missing(self):
        chamadas = []

        class FakeModels:
            def generate_content(self, model, **_kwargs):
                chamadas.append(model)
                if model == "missing-model":
                    raise RuntimeError("404 model not found")
                return SimpleNamespace(text="resposta")

        with (
            patch("ai_service._cliente", return_value=SimpleNamespace(models=FakeModels())),
            patch("ai_service.obter_modelos_disponiveis", return_value=["missing-model", "working-model"]),
        ):
            resultado = _gerar_com_retry("prompt")

        self.assertEqual(resultado, "resposta")
        self.assertEqual(chamadas, ["missing-model", "working-model"])

    def test_general_ai_uses_fallback_model_after_transient_failure(self):
        chamadas = []

        class FakeModels:
            def generate_content(self, model, **_kwargs):
                chamadas.append(model)
                if model == "primary-model":
                    raise RuntimeError("503 service unavailable")
                return SimpleNamespace(text="resposta")

        with (
            patch("ai_service._cliente", return_value=SimpleNamespace(models=FakeModels())),
            patch(
                "ai_service.obter_modelos_disponiveis",
                return_value=["primary-model", "fallback-model"],
            ),
        ):
            resultado = _gerar_com_retry("prompt")

        self.assertEqual(resultado, "resposta")
        self.assertEqual(chamadas, ["primary-model", "fallback-model"])

    def test_general_ai_leaves_transient_retries_to_the_queue(self):
        chamadas = []

        class FakeModels:
            def generate_content(self, **_kwargs):
                chamadas.append(True)
                raise RuntimeError("503 service unavailable")

        with (
            patch("ai_service._cliente", return_value=SimpleNamespace(models=FakeModels())),
            patch("ai_service.obter_modelos_disponiveis", return_value=["primary-model"]),
        ):
            with self.assertRaises(ErroProvedorAI):
                _gerar_com_retry("prompt")

        self.assertEqual(len(chamadas), 1)

    def test_question_generation_uses_fallback_model_after_transient_failure(self):
        chamadas = []

        class FakeModels:
            def generate_content(self, model, **_kwargs):
                chamadas.append(model)
                if model == "primary-model":
                    raise RuntimeError("503 service unavailable")
                return SimpleNamespace(text=json.dumps({"questoes": [questao_base()]}))

        with (
            patch(
                "simulado_pdf._obter_cliente_genai",
                return_value=SimpleNamespace(models=FakeModels()),
            ),
            patch(
                "simulado_pdf.obter_modelos_disponiveis",
                return_value=["primary-model", "fallback-model"],
            ),
        ):
            resultado = _solicitar_lote_questoes_ia(
                "Matemática",
                1,
                1,
                "Médio",
            )

        self.assertEqual(chamadas, ["primary-model", "fallback-model"])
        self.assertEqual(len(resultado), 1)


class ResumoTests(unittest.TestCase):
    def test_summary_cache_reuses_generated_content_across_accent_variants(self):
        dados = {
            "titulo": "Resumo de Química",
            "subtopicos": [{"subtitulo": "Ligações", "conteudo": "Conteúdo."}],
            "exemplos_perguntas": ["Exemplo um", "Exemplo dois", "Exemplo três"],
            "checklist_revisao": ["Revisar ligações"],
        }
        with tempfile.TemporaryDirectory() as pasta:
            with patch("database.DB_NAME", os.path.join(pasta, "resumos.db")):
                database.init_db()
                with patch(
                    "ai_service._gerar_com_retry",
                    return_value=json.dumps(dados, ensure_ascii=False),
                ) as gerar:
                    primeiro = gerar_resumo_aprofundado_subtopicos("Química")
                    segundo = gerar_resumo_aprofundado_subtopicos(" quimica ")

        self.assertEqual(primeiro, segundo)
        gerar.assert_called_once()

    def test_summary_retries_invalid_json_once(self):
        dados = {
            "titulo": "Resumo de Química",
            "subtopicos": [],
            "exemplos_perguntas": ["Exemplo um", "Exemplo dois", "Exemplo três"],
            "checklist_revisao": [],
        }
        with tempfile.TemporaryDirectory() as pasta:
            with patch("database.DB_NAME", os.path.join(pasta, "resumos.db")):
                database.init_db()
                with patch(
                    "ai_service._gerar_com_retry",
                    side_effect=["não é JSON", json.dumps(dados, ensure_ascii=False)],
                ) as gerar:
                    resultado = gerar_resumo_aprofundado_subtopicos("Química")

        self.assertEqual(resultado["titulo"], dados["titulo"])
        self.assertEqual(gerar.call_count, 2)

    def test_summary_pdf_replaces_decorative_symbols_and_keeps_portuguese(self):
        dados = {
            "titulo": "Energia 🔬 e matéria",
            "subtopicos": [
                {
                    "subtitulo": "Variação: ΔE ≤ 10",
                    "conteudo": "H₂O → H₂ + O₂; raiz √9 = 3 • reação — exemplo.",
                }
            ],
            "exemplos_perguntas": ["Como ocorre a reação?"],
            "checklist_revisao": ["Revisar a transformação."],
        }

        pdf, _ = montar_pdf_resumo_de_dados(dados, "Química")
        texto_limpo = _limpar_texto_resumo(
            "ação 🔬 ΔE ≤ 10; H₂O → fim • item — raiz √9"
        )

        self.assertTrue(pdf.getvalue().startswith(b"%PDF"))
        self.assertIn("ação", texto_limpo)
        self.assertIn("Delta E <= 10", texto_limpo)
        self.assertIn("H2O -> fim - item - raiz de 9", texto_limpo)
        self.assertNotIn("🔬", texto_limpo)
        self.assertNotIn("→", texto_limpo)


class LimitesUsoIATests(unittest.TestCase):
    def test_gemini_task_status_and_safe_payload_are_persisted(self):
        with tempfile.TemporaryDirectory() as pasta:
            with patch("database.DB_NAME", os.path.join(pasta, "fila.db")):
                fila = FilaSobrecargaGemini(max_concorrencia=1)

                async def processar():
                    resultado = await fila.executar(
                        lambda: "concluído",
                        tipo="resumo",
                        user_id=34,
                        payload={"assunto": "Química", "caracteres": 120},
                    )
                    await fila.parar()
                    return resultado

                self.assertEqual(asyncio.run(processar()), "concluído")
                tarefa = database.obter_tarefa_gemini(1)

        self.assertIsNotNone(tarefa)
        self.assertEqual(tarefa["status"], "done")
        self.assertEqual(tarefa["user_id"], 34)
        self.assertEqual(tarefa["payload"], {"assunto": "Química", "caracteres": 120})

    def test_daily_limit_and_cooldown_are_applied_per_user_and_command(self):
        with tempfile.TemporaryDirectory() as pasta:
            with patch("database.DB_NAME", os.path.join(pasta, "limites.db")):
                database.init_db()
                permitido, motivo, _, _ = database.registrar_uso_pesado(
                    34, "simulado", 60, 3
                )
                self.assertTrue(permitido)
                self.assertIsNone(motivo)

                permitido, motivo, espera, _ = database.registrar_uso_pesado(
                    34, "simulado", 60, 3
                )
                self.assertFalse(permitido)
                self.assertEqual(motivo, "cooldown")
                self.assertGreater(espera, 0)

                for _ in range(2):
                    permitido, _, _, _ = database.registrar_uso_pesado(
                        34, "simulado", 0, 3
                    )
                    self.assertTrue(permitido)

                permitido, motivo, _, _ = database.registrar_uso_pesado(
                    34, "simulado", 0, 3
                )
                self.assertFalse(permitido)
                self.assertEqual(motivo, "limite_diario")

                permitido, motivo, _, _ = database.registrar_uso_pesado(
                    34, "correcao_redacao", 60, 5
                )
                self.assertTrue(permitido)
                self.assertIsNone(motivo)

    def test_cached_request_skips_gemini_queue(self):
        user = SimpleNamespace(id=345)
        update = SimpleNamespace(
            message=SimpleNamespace(reply_text=AsyncMock()),
            effective_user=user,
        )

        async def execute():
            with (
                patch.object(bot, "_adquirir_usuario", new_callable=AsyncMock, return_value=True),
                patch.object(bot, "_liberar_usuario", new_callable=AsyncMock) as release,
                patch.object(bot.FILA_GEMINI, "executar", new_callable=AsyncMock) as queued,
            ):
                resultado, ok = await bot._executar_com_fila_sob_demanda(
                    update,
                    lambda: {"cached": True},
                    tipo="resumo",
                    payload={"assunto": "Química"},
                    cache_hit=True,
                )
                queued.assert_not_awaited()
                release.assert_awaited_once_with(user.id)
                return resultado, ok

        resultado, ok = asyncio.run(execute())
        self.assertTrue(ok)
        self.assertEqual(resultado, {"cached": True})


class CorrecaoQuestoesTests(unittest.TestCase):
    def test_correction_compares_student_answers_and_recomputes_totals(self):
        resposta = {
            "titulo": "Correção de questões",
            "questoes": [
                {
                    "numero": 1,
                    "questao_resumida": "Questão sobre proporção.",
                    "resposta_aluno": "A",
                    "resposta_correta": "A",
                    "resolucao": (
                        "As grandezas mantêm a mesma razão em todas as etapas do cálculo. "
                        "Divida a quantidade produzida pela área ou pelo volume pertinente, "
                        "mantenha as unidades e compare o resultado com as alternativas."
                    ),
                    "topico": "Proporção",
                },
                {
                    "numero": 2,
                    "questao_resumida": "Questão sobre porcentagem.",
                    "resposta_aluno": "B",
                    "resposta_correta": "C",
                    "resolucao": (
                        "A variação percentual é obtida dividindo a diferença pelo valor inicial. "
                        "Em seguida, multiplique o quociente por 100 e confira se o percentual "
                        "descreve a mudança em relação à base correta."
                    ),
                    "topico": "Porcentagem",
                },
            ],
        }
        with patch("ai_service._gerar_com_retry", return_value=json.dumps(resposta)):
            dados = corrigir_questoes_estruturadas_texto(
                "Questão 1: enunciado completo com alternativas. Minha resposta: A. "
                "Questão 2: outro enunciado completo. Minha resposta: B."
            )

        self.assertEqual([item["acertou"] for item in dados["questoes"]], [True, False])
        self.assertEqual(dados["total_acertos"], 1)
        self.assertEqual(dados["total_erros"], 1)

    def test_question_correction_report_renders_results_and_explanations(self):
        pdf, resumo = montar_pdf_correcao_questoes(
            {
                "titulo": "Correção da lista",
                "diagnostico_geral": "Revise porcentagem e registre os passos dos cálculos.",
                "questoes": [
                    {
                        "numero": "4",
                        "questao_resumida": "Uma questão sobre porcentagem.",
                        "resposta_aluno": "B",
                        "resposta_correta": "C",
                        "resolucao": "A diferença deve ser dividida pelo valor inicial e convertida em porcentagem.",
                        "topico": "Porcentagem",
                        "habilidade": "Interpretar variações percentuais.",
                        "analise_resposta": "A escolha usa o valor final como base, embora a variação parta do valor inicial.",
                        "passos_resolucao": ["Identifique a base inicial.", "Calcule a diferença.", "Divida pela base e converta em porcentagem."],
                        "acao_estudo": "Pratique a identificação da base em problemas de variação.",
                        "acertou": False,
                    },
                    {
                        "numero": "5",
                        "resposta_aluno": "A",
                        "resposta_correta": "A",
                        "resolucao": "A alternativa corresponde ao resultado encontrado pela regra de três.",
                        "topico": "Proporção",
                        "acertou": True,
                    },
                ],
            }
        )

        self.assertTrue(pdf.getvalue().startswith(b"%PDF"))
        self.assertIn("1 acerto(s), 1 erro(s)", resumo)


class FilaPorCategoriaTest(unittest.TestCase):
    def test_categoria_e_regras_por_tipo(self):
        self.assertEqual(categoria_gemini("simulado"), "simulado")
        self.assertEqual(categoria_gemini("correção de redação por mídia"), "redacao")
        self.assertEqual(categoria_gemini("correção de questões"), "correcao_questoes")
        self.assertEqual(regras_categoria_gemini("simulado")["teto"], 1)
        self.assertGreater(
            regras_categoria_gemini("resumo")["timeout_s"],
            regras_categoria_gemini("questões avulsas")["timeout_s"],
        )

    def test_segundo_simulado_nao_bloqueia_resumo(self):
        fila = FilaSobrecargaGemini(max_concorrencia=3)
        ordem = []
        lock = threading.Lock()

        def tarefa(nome, espera):
            def executar():
                time.sleep(espera)
                with lock:
                    ordem.append(nome)
                return nome
            return executar

        async def rodar():
            return await asyncio.gather(
                fila.executar(tarefa("simulado1", 0.25), tipo="simulado"),
                fila.executar(tarefa("simulado2", 0.01), tipo="simulado"),
                fila.executar(tarefa("resumo", 0.01), tipo="resumo"),
            )

        resultados = asyncio.run(rodar())
        self.assertEqual(sorted(resultados), ["resumo", "simulado1", "simulado2"])
        # Resumo fura a frente do 2º simulado (teto de 1) e termina antes dele.
        self.assertLess(ordem.index("resumo"), ordem.index("simulado2"))

    def test_timeout_por_categoria_libera_worker_sem_retry(self):
        fila = FilaSobrecargaGemini(max_concorrencia=1)
        chamadas = []

        def demorar():
            chamadas.append(True)
            time.sleep(0.3)
            return "tarde"

        async def rodar():
            with self.assertRaisesRegex(RuntimeError, "tempo limite"):
                await fila.executar(demorar, tipo="questões avulsas", timeout_s=0.05)
            return await fila.executar(lambda: "ok", tipo="resumo")

        self.assertEqual(asyncio.run(rodar()), "ok")
        self.assertEqual(len(chamadas), 1)


class NomeTempoELimiteTest(unittest.TestCase):
    def test_tempo_simulado_e_questoes_maior_que_o_resto(self):
        fila = FilaSobrecargaGemini(max_concorrencia=3)
        self.assertGreater(
            fila.estimar_segundos(tipo="simulado", lotes=1),
            fila.estimar_segundos(tipo="resumo"),
        )
        self.assertGreater(
            fila.estimar_segundos(tipo="questões avulsas"),
            fila.estimar_segundos(tipo="proposta de redação"),
        )
        self.assertGreater(
            fila.estimar_segundos(tipo="simulado", lotes=9),
            fila.estimar_segundos(tipo="simulado", lotes=1),
        )

    def test_menu_mostra_nome_aviso_ia_e_limite_simulado(self):
        texto = bot._texto_menu_inicial("Maria Silva")
        self.assertIn("Maria Silva", texto)
        self.assertIn("gerados com ajuda de IA", texto)
        self.assertIn("erro temporário da API", texto)
        self.assertIn("limite de 3 por dia", texto)
        self.assertIn("não prejudicar os outros alunos", texto)

    def test_erro_avisa_api_de_ia(self):
        texto = bot._mensagem_erro_operacao(RuntimeError("503"))
        self.assertIn("erro temporário da API de IA", texto)
        self.assertIn("Já vai ser resolvido", texto)


if __name__ == "__main__":
    unittest.main()
