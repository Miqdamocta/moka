import unittest
from unittest.mock import patch

from moka import orchestrator


class ClassificationTests(unittest.TestCase):
    def test_personal_questions_stay_in_chat(self):
        self.assertEqual(orchestrator.classify("Kamu suka kopi?"), orchestrator.CHAT)
        self.assertEqual(orchestrator.classify("Aku capek banget hari ini"), orchestrator.CHAT)
        self.assertEqual(orchestrator.classify("Halo Moka"), orchestrator.CHAT)
        self.assertEqual(orchestrator.classify("Makasih ya"), orchestrator.CHAT)
        self.assertEqual(orchestrator.classify("Apa kabar?"), orchestrator.CHAT)
        self.assertEqual(orchestrator.classify("Kamu suka model Moka?"), orchestrator.CHAT)
        self.assertEqual(orchestrator.classify("Kamu suka model Moka?"), orchestrator.CHAT)
        self.assertEqual(orchestrator.classify("Kamu suka Moka?"), orchestrator.CHAT)

    def test_factual_questions_use_fact_path(self):
        self.assertEqual(orchestrator.classify("Berapa tinggi Monas?"), orchestrator.FACT)
        self.assertEqual(orchestrator.classify("Siapa presiden Indonesia sekarang?"), orchestrator.FACT)
        self.assertEqual(orchestrator.classify("Apa itu yuri?"), orchestrator.FACT)
        self.assertEqual(orchestrator.classify("Apa arti kata 'senang'?"), orchestrator.FACT)

    def test_shared_entrypoint_routes_fact_to_research_stage(self):
        with patch("moka.orchestrator.research_answer", return_value="Sumber menyebut jawabannya."):
            kind, text = orchestrator.respond("Berapa tinggi Monas?")
        self.assertEqual(kind, orchestrator.FACT)
        self.assertEqual(text, "Sumber menyebut jawabannya.")

    def test_identity_is_separate(self):
        self.assertEqual(orchestrator.classify("Kamu siapa?"), orchestrator.IDENTITY)


class ReplyFormattingTests(unittest.TestCase):
    def test_removes_service_sentence_without_truncating_other_content(self):
        reply = (
            "Aku suka kopi. Aromanya menenangkan. "
            "Apakah ada yang bisa saya bantu hari ini?"
        )
        self.assertEqual(
            orchestrator._coherent_trim(reply, "kopi", 4),
            "Aku suka kopi. Aromanya menenangkan.",
        )

    def test_does_not_discard_long_but_relevant_sentence(self):
        reply = "Yuri adalah genre fiksi tentang hubungan romantis antar perempuan. " * 2
        result = orchestrator._coherent_trim(reply, "Apa itu yuri?", 4)
        self.assertIn("Yuri adalah genre", result)
        self.assertLessEqual(len(result), len(reply))

    def test_identity_answer_is_deterministic(self):
        self.assertIn("asisten AI", orchestrator.identity("Kamu siapa?"))

    def test_chat_uses_history(self):
        with (
            patch("moka.webresearch.research", return_value=None),
            patch("moka.client.ask", return_value=(
                "Kedengarannya harimu melelahkan, Ma. Bagian mana yang paling bikin capek?"
            )) as ask,
        ):
            reply = orchestrator.chat(
                "Aku capek banget hari ini, hiks",
                history=[
                    {"role": "user", "content": "Aku kerja dari pagi."},
                    {"role": "assistant", "content": "Semangat, Ma."},
                ],
            )
        self.assertIn("melelahkan", reply)
        self.assertEqual(ask.call_count, 1)
        self.assertTrue(ask.call_args.args[0])

    def test_chat_falls_back_to_relevant_response_not_failure_text(self):
        with (
            patch("moka.webresearch.research", return_value=None),
            patch("moka.client.ask", return_value="Ma, saya capek banget juga. (Beralih ke bahasa Indonesia)"),
        ):
            reply = orchestrator.chat("Aku capek banget sama keadaan ini, hiks")
        self.assertIn("melelahkan", reply)
        self.assertNotIn("bantu", reply.lower())

    def test_chat_searches_web_summarizes_and_saves_needed_info(self):
        found = {
            "query": "sejarah monas",
            "text": "[Monumen Nasional]\nMonumen Nasional dibangun tahun 1961 dan tingginya 132 meter.",
            "sources": ["https://id.wikipedia.org/wiki/Monumen_Nasional"],
        }
        saved = {}

        def fake_index(text, source):
            saved.update(text=text, source=source)
            return 1, "/local/knowledge.sqlite"

        with (
            patch("moka.webresearch.research", return_value=found) as research,
            patch("moka.rag.index_text", side_effect=fake_index),
            patch("moka.client.ask", return_value=(
                "Monumen Nasional dibangun tahun 1961 dan tingginya 132 meter."
            )) as ask,
        ):
            reply = orchestrator.chat("Ceritain dong sejarah Monas")
        research.assert_called_once()
        self.assertEqual(research.call_args.kwargs.get("save"), False)
        system = ask.call_args.kwargs["system"]
        self.assertIn("Hasil pencarian web", system)
        self.assertIn("132 meter", system)
        self.assertIn("132 meter", reply)
        self.assertIn("sejarah monas", saved["text"])
        self.assertIn("Monumen Nasional dibangun", saved["text"])
        self.assertIn("ringkasan-web:", saved["source"])
        self.assertIn("wikipedia.org", saved["source"])

    def test_chat_does_not_save_web_refusal_or_invented_number(self):
        found = {
            "query": "Monas",
            "text": "Monumen Nasional setinggi 132 meter.",
            "sources": ["https://id.wikipedia.org/wiki/Monumen_Nasional"],
        }
        with (
            patch("moka.webresearch.research", return_value=found),
            patch("moka.rag.index_text") as index,
            patch("moka.client.ask", return_value=(
                "Maaf, saya tidak memiliki data yang tepat tentang Monas."
            )),
        ):
            orchestrator.chat("Ceritain dong tentang Monas")
        index.assert_not_called()
        with (
            patch("moka.webresearch.research", return_value=found),
            patch("moka.rag.index_text") as index,
            patch("moka.client.ask", return_value=(
                "Monumen Nasional setinggi 132 meter dibangun tahun 1795."
            )),
        ):
            orchestrator.chat("Ceritain dong tentang Monas")
        index.assert_not_called()

    def test_chat_web_search_can_be_disabled_for_tests_or_offline(self):
        with (
            patch.dict("os.environ", {"MOKA_CHAT_WEB": "0"}, clear=True),
            patch("moka.webresearch.research") as research,
            patch("moka.client.ask", return_value="Hai juga, Ma. Ada cerita seru?"),
        ):
            orchestrator.chat("Ceritain dong sejarah Monas")
        research.assert_not_called()

    def test_personal_chat_skips_web_search_even_when_enabled(self):
        with (
            patch("moka.webresearch.research") as research,
            patch("moka.client.ask", return_value="Aku dengerin, Ma."),
        ):
            orchestrator.chat("Aku capek banget hari ini, hiks")
        research.assert_not_called()

    def test_persona_cache_refreshes_when_file_changes(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "persona.md")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("persona satu")
            with patch.dict("os.environ", {"MOKA_PERSONA": path}):
                self.assertEqual(orchestrator.persona(), "persona satu")
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write("persona dua yang lebih panjang")
                self.assertEqual(orchestrator.persona(), "persona dua yang lebih panjang")

    def test_failed_chat_returns_empty_response_for_shared_entrypoint(self):
        with patch("moka.orchestrator.chat", return_value=""):
            kind, text = orchestrator.respond("Apa kabar?")
        self.assertEqual(kind, orchestrator.CHAT)
        self.assertTrue(text)


if __name__ == "__main__":
    unittest.main()
