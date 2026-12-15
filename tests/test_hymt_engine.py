"""Test optional Hy-MT2 local-only backend without downloading any model or binary."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent


def load_backend():
    spec = importlib.util.spec_from_file_location("hym_backend_test", ROOT / "streaming_pipeline.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {
        "numpy": mock.MagicMock(),
        "scipy": mock.MagicMock(),
        "scipy.signal": mock.MagicMock(),
        "pyaudiowpatch": mock.MagicMock(),
    }):
        spec.loader.exec_module(module)
    return module


class HyMT2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_backend()

    def test_hym3_uses_official_separate_model_file(self):
        filename, url, tree = self.mod.hym_model_spec("Hy-MT3")
        self.assertEqual(filename, "Hy-MT3-1.8B-Q4_K_M.gguf")
        self.assertIn("huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/", url)
        self.assertIn("Hy-MT3-1.8B-GGUF/tree/main", tree)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            exe = folder / "runtime" / "llama-server.exe"
            exe.parent.mkdir()
            exe.touch()
            model = folder / "models" / filename
            model.parent.mkdir()
            with model.open("wb") as file:
                file.truncate(500_000_001)
            self.assertTrue(self.mod.hym_ready(folder, model_version="Hy-MT3"))
            self.assertFalse(self.mod.hym_ready(folder))
        backend = self.mod.HyMT2Backend("unused", model_version="Hy-MT3")
        self.assertEqual(backend.model_filename, filename)

    def test_hym3_metadata_and_download_use_selected_publisher(self):
        digest = "e" * 64
        response = mock.MagicMock()
        response.headers = {"X-Linked-Etag": digest, "X-Linked-Size": "1350000000"}
        opener = mock.MagicMock()
        opener.open.return_value = response
        with mock.patch.object(self.mod.urlrequest, "build_opener", return_value=opener):
            self.assertEqual(self.mod._hym_model_metadata("Hy-MT3"), (digest, 1350000000))
        self.assertIn("Hy-MT3-1.8B-Q4_K_M.gguf", opener.open.call_args.args[0].full_url)
        with tempfile.TemporaryDirectory() as temp:
            with mock.patch.object(self.mod, "_hym_model_metadata", return_value=(digest, 1350000000)), \
                    mock.patch.object(self.mod, "_hym_download") as download, \
                    mock.patch.object(self.mod, "find_hym_server", return_value=Path("llama-server.exe")):
                self.mod.setup_hym(temp, lambda _: None, model_version="Hy-MT3")
            self.assertEqual(download.call_args.args[1].name, self.mod.HYM3_FILE)
            self.assertIn("tencent/Hy-MT3", download.call_args.args[0])

    def test_hym3_style_prompt_preserves_source_and_current_terms(self):
        source = "Could you check the API endpoint?"
        prompt = self.mod._build_hym3_prompt(source, "en")
        self.assertTrue(prompt.endswith(source))
        self.assertIn("translation style must strictly conform", prompt)
        self.assertIn("API 엔드포인트", prompt)
        self.assertNotIn("payment terms", prompt)
        with mock.patch.object(self.mod, "_hym_json", side_effect=OSError("blocked")) as query:
            self.assertEqual(self.mod._hym_runtime_asset("Hy-MT3"), self.mod.HYM3_PINNED_WIN_CPU)
            query.assert_not_called()

    def test_hym3_profiles_keep_prior_utterances_out(self):
        source = "Please check the API endpoint."
        backend = self.mod.HyMT2Backend("unused", model_version="Hy-MT3")
        with mock.patch.object(backend, "translate", side_effect=["A", "B", "C"]) as translate:
            results = backend.compare_translation_profiles([(source, "en")])
        self.assertEqual([row["profile"] for row in results], ["previous", "basic", "style"])
        self.assertEqual([call.args[0] for call in translate.call_args_list], [source]*3)
        prompt = self.mod._build_hym3_prompt(source, "en", domain="business")
        self.assertIn("Context: business or purchasing conversation.", prompt)
        self.assertIn("Reference the following translations:", prompt)
        self.assertTrue(prompt.endswith(source))
        self.assertNotIn("Context:", self.mod._build_hym3_prompt(source, "en", domain="unknown"))

    def test_hym3_review_is_optional_and_preserves_numbers(self):
        backend = self.mod.HyMT2Backend("unused", model_version="Hy-MT3")
        source = "Could you extend it to 60 days?"
        original = "당신이 60일로 연장해 주실 수 있나요?"
        revised = "60일로 연장해 주실 수 있나요?"
        with mock.patch.object(backend, "translate", side_effect=[original, revised]) as translate:
            self.assertEqual(backend.translate_final(source, "en", can_review=lambda: True), revised)
            self.assertEqual(translate.call_count, 2)
        with mock.patch.object(backend, "translate", return_value=original) as translate:
            self.assertEqual(backend.translate_final(source, "en"), original)
            self.assertEqual(translate.call_count, 1)
        self.assertEqual(self.mod._prefer_review(source, original, "90일로 연장해 주실 수 있나요?"), original)
        self.assertEqual(self.mod._prefer_review(source, original, "60일로 연장해 드릴 수 없어요."), original)
        with mock.patch.object(backend, "translate", side_effect=[original, RuntimeError("timeout")]):
            self.assertEqual(backend.translate_final(source, "en", can_review=lambda: True), original)

    def test_hym3_installer_ignores_latest_release_without_cpu_assets(self):
        with mock.patch.object(self.mod, "_hym_json",
                               return_value={"tag_name": "v1.1.1", "assets": []}) as query:
            url, digest, name = self.mod._hym_runtime_asset("Hy-MT3")
        query.assert_not_called()
        self.assertEqual(name, "llama-b13171-bin-win-cpu-x64.zip")
        self.assertEqual(url, "https://github.com/ggml-org/llama.cpp/releases/download/b13171/" + name)
        self.assertEqual(digest, "5d91f747a77f5418ba825ec7f6b7a51c31fdbada720a51ad6ba3c3982525fbef")
        self.assertNotEqual(self.mod.HYM3_PINNED_WIN_CPU, self.mod.HYM_PINNED_WIN_CPU)

    def test_hym3_installer_reuses_previously_downloaded_model(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            model = folder / "models" / self.mod.HYM3_FILE
            model.parent.mkdir()
            with model.open("wb") as file:
                file.truncate(500_000_001)
            with mock.patch.object(self.mod, "_hym_model_metadata") as metadata, \
                    mock.patch.object(self.mod, "_hym_download") as download, \
                    mock.patch.object(self.mod, "find_hym_server", return_value=Path("llama-server.exe")):
                self.mod.setup_hym(folder, lambda _: None, model_version="Hy-MT3")
            metadata.assert_not_called()
            download.assert_not_called()

    def test_runtime_install_does_not_rename_directory(self):
        import zipfile
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            model = folder / "models" / self.mod.HYM3_FILE
            model.parent.mkdir()
            with model.open("wb") as handle:
                handle.truncate(500_000_001)
            archive = folder / self.mod.HYM3_PINNED_WIN_CPU[2]
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("bin/llama-server.exe", b"test executable")
                output.writestr("bin/ggml.dll", b"test library")
            with mock.patch.object(self.mod, "_hym_download", return_value=archive) as download, \
                    mock.patch.object(self.mod.os, "replace", side_effect=PermissionError("WinError 5")) as rename:
                self.mod.setup_hym(folder, lambda _: None, model_version="Hy-MT3")
            rename.assert_not_called()
            download.assert_called_once()
            server = self.mod.find_hym_server(folder)
            self.assertIsNotNone(server)
            self.assertEqual(server.read_bytes(), b"test executable")
            self.assertEqual((server.parent / "ggml.dll").read_bytes(), b"test library")
            self.assertTrue(self.mod.hym_ready(folder, model_version="Hy-MT3"))

    def test_runtime_partial_generation_never_counts_as_installed(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            partial = folder / "runtime-versions" / "runtime-partial"
            partial.mkdir(parents=True)
            (partial / "llama-server.exe").touch()
            self.assertIsNone(self.mod.find_hym_server(folder))
            (partial / ".complete").write_text("../llama-server.exe", encoding="utf-8")
            self.assertIsNone(self.mod.find_hym_server(folder))
            (partial / ".complete").write_text("llama-server.exe", encoding="utf-8")
            self.assertEqual(self.mod.find_hym_server(folder), partial / "llama-server.exe")

    def test_runtime_extraction_failure_preserves_archive_and_hides_partial(self):
        import zipfile
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            model = folder / "models" / self.mod.HYM3_FILE
            model.parent.mkdir()
            with model.open("wb") as handle:
                handle.truncate(500_000_001)
            archive = folder / self.mod.HYM3_PINNED_WIN_CPU[2]
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("llama-server.exe", b"test")
                output.writestr("../unsafe.dll", b"test")
            with mock.patch.object(self.mod, "_hym_download", return_value=archive):
                with self.assertRaises(RuntimeError):
                    self.mod.setup_hym(folder, lambda _: None, model_version="Hy-MT3")
            self.assertTrue(archive.is_file())
            self.assertIsNone(self.mod.find_hym_server(folder))

    def test_model_and_runtime_are_optional(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertFalse(self.mod.hym_ready(temp))
            self.assertIsNone(self.mod.find_hym_server(temp))
            self.assertFalse((Path(temp) / "models").exists())

    def test_model_ready_with_local_server_without_external_download(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            exe = folder / "runtime" / "llama-server.exe"
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"not an executable")
            model = folder / "models" / self.mod.HYM_FILE
            model.parent.mkdir(parents=True)
            with model.open("wb") as handle:
                handle.truncate(500_000_001)
            self.assertTrue(self.mod.hym_ready(folder))

    def test_xet_metadata_head_supplies_sha_without_lfs_tree(self):
        digest = "a" * 64
        response = mock.MagicMock()
        response.headers = {
            "X-Linked-Etag": '"' + digest + '"',
            "X-Linked-Size": "1130000000",
        }
        opener = mock.MagicMock()
        opener.open.return_value = response
        with mock.patch.object(
            self.mod.urlrequest, "build_opener", return_value=opener
        ), mock.patch.object(self.mod, "_hym_json", side_effect=AssertionError(
            "Xet metadata does not need LFS tree"
        )):
            result = self.mod._hym_model_metadata()
        self.assertEqual(result, (digest, 1130000000))
        self.assertEqual(opener.open.call_args.args[0].get_method(), "HEAD")

    def test_hugging_face_xet_redirect_302_contains_verified_metadata(self):
        # Hugging Face Xet serves metadata on the *redirect* response; an
        # automatic redirect to the CDN would lose these headers.
        from urllib.error import HTTPError
        digest = "c" * 64
        headers = {
            "X-Linked-Etag": '"' + digest + '"',
            "X-Linked-Size": "1130000000",
        }
        redirected = HTTPError(
            self.mod.HYM_MODEL_URL, 302, "Found", headers, None
        )
        opener = mock.MagicMock()
        opener.open.side_effect = redirected
        with mock.patch.object(
            self.mod.urlrequest, "build_opener", return_value=opener
        ), mock.patch.object(self.mod, "_hym_json",
                            side_effect=AssertionError("No tree request")):
            result = self.mod._hym_model_metadata()
        self.assertEqual(result, (digest, 1130000000))

    def test_windows_cpu_asset_sha256_from_official_release(self):
        asset = {
            "name": "llama-b12122-bin-win-cpu-x64.zip",
            "digest": "sha256:" + "b" * 64,
            "browser_download_url":
                "https://github.com/ggml-org/llama.cpp/releases/download/b12122/"
                "llama-b12122-bin-win-cpu-x64.zip",
        }
        with mock.patch.object(
            self.mod, "_hym_json", return_value={"assets": [asset]}
        ):
            url, digest, name = self.mod._hym_runtime_asset()
        self.assertEqual(name, asset["name"])
        self.assertEqual(digest, "b" * 64)
        self.assertEqual(url, asset["browser_download_url"])

    def test_official_sha_pinned_fallback_when_release_api_has_no_digest(self):
        with mock.patch.object(
            self.mod, "_hym_json",
            return_value={"assets": [{
                "name": "llama-b12122-bin-win-cpu-x64.zip",
                "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b12122/llama-b12122-bin-win-cpu-x64.zip",
                "digest": None,
            }]}
        ):
            result = self.mod._hym_runtime_asset()
        self.assertEqual(result, self.mod.HYM_PINNED_WIN_CPU)
        self.assertEqual(len(result[1]), 64)

    def test_official_sha_pinned_fallback_when_api_is_blocked(self):
        with mock.patch.object(
            self.mod, "_hym_json", side_effect=OSError("HTTP 403")
        ):
            result = self.mod._hym_runtime_asset()
        self.assertEqual(result, self.mod.HYM_PINNED_WIN_CPU)

    def test_installer_error_is_visible_and_saved(self):
        src = (ROOT / "app_core.py").read_text(encoding="utf-8")
        self.assertIn('text="설치 오류 확인"', src)
        self.assertIn('install_error.log', src)
        self.assertIn('self.status.set(f"{version} 설치 실패 · {data[:190]}")', src)

    def test_only_trusted_official_sha256_downloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                self.mod._hym_download(
                    "https://github.com/ggml-org/llama.cpp/releases/download/x/test.zip",
                    Path(tmp) / "test.zip", "", 100, lambda _: None
                )
            with self.assertRaisesRegex(RuntimeError, "허용되지 않은"):
                self.mod._hym_download(
                    "https://example.org/malicious.zip",
                    Path(tmp) / "malicious.zip", "a" * 64, 100, lambda _: None
                )

    def test_cpu_server_translates_via_localhost_and_preserves_numbers(self):
        backend = self.mod.HyMT2Backend("unused")
        backend.port = 14811
        backend.process = mock.MagicMock()
        backend.process.poll.return_value = None
        response = mock.MagicMock()
        response.read.return_value = json.dumps({
            "choices": [{"message": {"content": "결제 기한을 60일로 연장해 주세요."}}]
        }).encode("utf-8")
        manager = mock.MagicMock()
        manager.__enter__.return_value = response
        with mock.patch.object(
            self.mod.urlrequest, "urlopen", return_value=manager
        ) as urlopen:
            result = backend.translate("Please extend the payment terms to 60 days.", "en")
        self.assertEqual(result, "결제 기한을 60일로 연장해 주세요.")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:14811/v1/chat/completions")
        body = json.loads(request.data)
        self.assertEqual(body["temperature"], 0)
        self.assertTrue(body["messages"][0]["content"].endswith("60 days."))
        self.assertFalse(body["stream"])

    def test_style_profile_keeps_source_and_terminology_separate(self):
        build = self.mod._build_hym_prompt
        source = "Could you check the API endpoint? Sure, let me take a look."
        old = build(source, "en", "legacy")
        new = build(source, "en", "style")
        self.assertNotEqual(old, new)
        for prompt in (old, new):
            self.assertTrue(prompt.endswith(source))
        self.assertIn("API endpoint translates to API 엔드포인트", new)
        self.assertIn("Omit unnecessary pronouns", new)
        self.assertIn("separate questions and replies", new)
        self.assertIn("consistent polite register", new)
        self.assertNotIn("API endpoint translates to", build("See you tomorrow.", "en"))
        self.assertTrue(build("ありがとうございます。", "ja").endswith("ありがとうございます。"))
        with self.assertRaises(ValueError):
            build(source, "en", "unknown")

    def test_comparison_runs_same_source_with_both_profiles(self):
        backend = self.mod.HyMT2Backend("unused")
        source = "Could you check the logs?"
        with mock.patch.object(backend, "translate", side_effect=["기존", "개선"]) as translate:
            results = backend.compare_translation_profiles([(source, "en")])
        self.assertEqual(translate.call_args_list, [
            mock.call(source, "en", prompt_profile="legacy"),
            mock.call(source, "en", prompt_profile="style"),
        ])
        self.assertEqual([row["translation"] for row in results], ["기존", "개선"])
        self.assertTrue(all(row["seconds"] >= 0 for row in results))

    def test_translation_prompt_preserves_negation_without_past_speech(self):
        backend = self.mod.HyMT2Backend("unused")
        backend.port = 14811
        backend.process = mock.MagicMock()
        backend.process.poll.return_value = None
        response = mock.MagicMock()
        response.read.return_value = json.dumps({
            "choices": [{"message": {"content": "결제 기한을 연장할 수 있을지 모르겠습니다."}}]
        }).encode("utf-8")
        manager = mock.MagicMock()
        manager.__enter__.return_value = response
        original = "I'm not sure if I can do that, Andrea."
        with mock.patch.object(self.mod.urlrequest, "urlopen", return_value=manager) as opened:
            backend.translate(original, "en")
        prompt = json.loads(opened.call_args.args[0].data)["messages"][0]["content"]
        self.assertTrue(prompt.endswith(original))
        self.assertIn("Preserve negation", prompt)
        self.assertIn("Do not guess or add missing speech.", prompt)
        self.assertIn("natural, polite Korean", prompt)
        self.assertNotIn("PREVIOUS", prompt)
        self.assertNotIn("CURRENT (translate this only)", prompt)

    def test_purchase_intent_and_business_appreciation(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        order = "지난번과 같은 크기의 주문을 또 해주고 싶어요."
        self.assertEqual(
            fix("We also want to place another new order. The same size order as last time.",
                order, "en"),
            "지난번과 같은 규모의 주문을 하나 더 넣고 싶어요.",
        )
        self.assertEqual(fix("We want to order it for you again.", order, "en"), order)
        self.assertEqual(
            fix("I appreciate your help. And we appreciate your business, Andrea.",
                "도와주셔서 정말 감사합니다. 그리고 고객님의 지원도 정말 고마워요, 안드레아.", "en"),
            "도와주셔서 정말 감사합니다. 그리고 거래해 주셔서 정말 감사해요, 안드레아.",
        )
        support = "거래해 주셔서 감사해요. 고객님의 지원도 정말 고마워요."
        self.assertEqual(
            fix("We appreciate your business. We appreciate your support too.", support, "en"),
            support,
        )

    def test_confirmation_wording_preserves_the_following_reply(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        self.assertEqual(
            fix("Can you send me a quick email confirmation of the payment terms extension? Sure.",
                "결제 조건 연장에 대한 간단한 이메일 확인을 보내주실 수 있나요? 네.", "en"),
            "결제 기한 연장 건을 이메일로 간단히 확인해 주실 수 있나요? 네.",
        )

    def test_business_confirmation_and_follow_up_repairs(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        source = ("It works both ways. Thanks again. Can you send me a quick email "
                  "confirmation of the payment terms extension?")
        self.assertEqual(
            fix(source, "양방향으로 모두 효과가 있어요. 다시 한번 감사합니다. "
                "결제 조건 확장에 대한 빠른 이메일 확인을 보내주실 수 있나요?", "en"),
            "서로에게 도움이 되는 일이에요. 다시 한번 감사합니다. "
            "결제 기한 연장 건을 이메일로 간단히 확인해 주실 수 있나요?",
        )
        self.assertEqual(
            fix("It works both ways. The port sends and receives traffic.",
                "양방향으로 모두 효과가 있어요.", "en"),
            "양방향으로 모두 효과가 있어요.",
        )
        self.assertEqual(
            fix("I'll email you the new order. I'll keep an eye out for it.",
                "새 주문서를 이메일로 보내드릴게요. 그걸 기대하며 지켜보겠습니다.", "en"),
            "새 주문서를 이메일로 보내드릴게요. 메일이 오면 확인할게요.",
        )

    def test_meeting_translation_preserves_presentation_and_weekend_reply(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        self.assertEqual(fix("I'm looking forward to presenting it.",
                             "제시할 날짜를 기대하고 있어요.", "en"),
                         "발표할 생각에 기대돼요.")
        self.assertEqual(fix("Have a good weekend. You too.",
                             "주말 잘 보내세요. 당신도요.", "en"),
                         "주말 잘 보내세요. 네, 주말 잘 보내세요.")
        self.assertEqual(fix("You too.", "당신도요.", "en"), "당신도요.")
        hint = self.mod._hym_glossary_hint("I'll send an updated meeting invite.", "en")
        self.assertIn("updated meeting invite = 회의 초대장", hint)

    def test_received_agenda_is_not_a_schedule(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        korean = "제가 보낸 회의 일정을 받으셨나요? 네, 받았어요."
        self.assertEqual(
            fix("Did you get the agenda I sent out? Yes, I did.", korean, "en"),
            "제가 보낸 회의 안건을 받으셨나요? 네, 받았어요.",
        )
        self.assertEqual(
            fix("Did you get the schedule I sent out? Yes, I did.", korean, "en"),
            korean,
        )

    def test_cross_domain_translation_repairs_preserve_remaining_sentences(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        cases = (
            ("Traffic passes between the gateway and the server. It works both ways. Thanks.",
             "게이트와 서버 사이로 차량이 지나갑니다. 양방향으로 모두 작동합니다. 감사합니다.",
             "게이트웨이와 서버 사이로 트래픽이 흐릅니다. 양방향으로 모두 작동합니다. 감사합니다."),
            ("The customer pays on delivery. Please do not mark the order as paid yet.",
             "고객이 물건을 받을 때 결제했습니다. 아직 결제된 것으로 표시하지 마세요.",
             "고객이 물건을 받을 때 결제해요. 아직 결제된 것으로 표시하지 마세요."),
            ("I'll send the agenda. Could you send me the meeting link?",
             "프로그램을 보내줄게요. 회의 링크를 알려주실 수 있나요?",
             "회의 안건을 보내줄게요. 회의 링크를 알려주실 수 있나요?"),
            ("I'll send the program. Could you send me the meeting link?",
             "프로그램을 보내줄게요. 회의 링크를 알려주실 수 있나요?",
             "프로그램을 보내줄게요. 회의 링크를 알려주실 수 있나요?"),
        )
        for english, actual, expected in cases:
            with self.subTest(english=english):
                self.assertEqual(fix(english, actual, "en"), expected)

    def test_phone_call_preserves_medium_and_polite_register(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        visit = "청구서와 결제 조건에 대해 물어보러 왔습니다."
        self.assertEqual(
            fix("I'm calling about the invoice and the payment terms.", visit, "en"),
            "청구서와 결제 조건 때문에 연락드렸어요.",
        )
        self.assertEqual(
            fix("I came to ask about the invoice and the payment terms.", visit, "en"),
            visit,
        )
        self.assertEqual(
            fix("Hold on Andrea, let me see what I can do.",
                "잠깐 기다려, 안드레아. 방법이 있는지 확인해 볼게요.", "en"),
            "잠시만 기다려 주세요, 안드레아. 방법이 있는지 확인해 볼게요.",
        )

    def test_extension_variant_and_polite_goodbye(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        source = "You'd really be helping us out if you could extend it to 60 days?"
        self.assertEqual(
            fix(source, "60일로 늘려주시면 정말 큰 도움이 되실 거예요.", "en"),
            "60일로 연장해 주시면 저희에게 큰 도움이 될 거예요.",
        )
        self.assertEqual(
            fix(source, "60일로 늘려 주시면 정말 큰 도움이 되실 거예요.", "en"),
            "60일로 연장해 주시면 저희에게 큰 도움이 될 거예요.",
        )
        self.assertEqual(fix("Goodbye.", "안녕.", "en"), "안녕히 계세요.")
        self.assertEqual(fix("Hello.", "안녕.", "en"), "안녕.")

    def test_payment_translation_preserves_present_tense_and_beneficiary(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        self.assertEqual(
            fix("It's for a customer and they pay on delivery. I see.",
                "고객님한테 주는 물건이라서 물건을 받을 때 결제하셨어요. 알겠습니다.", "en"),
            "고객님한테 주는 물건이라서 물건을 받을 때 결제해요. 알겠습니다.",
        )
        past = "물건을 받을 때 결제하셨어요."
        self.assertEqual(fix("They paid on delivery.", past, "en"), past)
        self.assertEqual(
            fix("You'd really be helping us out if you could extend it to 60 days?",
                "60일까지 연장해 주시면 정말 도움이 되실 거예요.", "en"),
            "60일로 연장해 주시면 저희에게 큰 도움이 될 거예요.",
        )

    def test_business_repairs_preserve_intent_and_payer(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        self.assertEqual(fix("Let me see what I can do.", "보여드릴게요.", "en"),
                         "방법이 있는지 확인해 볼게요.")
        command = "결제는 물건을 받을 때 하세요."
        self.assertEqual(fix("They pay on delivery.", command, "en"),
                         "그쪽에서 물건을 받을 때 결제해요.")
        self.assertEqual(fix("Please pay on delivery.", command, "en"), command)
        self.assertEqual(fix("They pay on delivery?", command, "en"), command)
        natural = "그 고객은 물건을 받을 때 결제합니다."
        self.assertEqual(fix("They pay on delivery.", natural, "en"), natural)
        self.assertEqual(fix("We appreciate your business.",
                             "고객님의 방문을 정말 고마워요.", "en"),
                         "거래해 주셔서 정말 감사해요.")

    def test_bundled_offline_vocabulary_index_is_bounded_and_source_matched(self):
        self.assertEqual(len(self.mod._BUILTIN_TERMS), 310)
        self.assertEqual(len(self.mod._TERM_INDEX), 310)
        find = self.mod._lookup_builtin_terms
        self.assertEqual(find("Access. Control is important."), [])
        self.assertEqual(find("The microprocessor is fast."), [])
        self.assertEqual(find("API endpoint", 0), [])
        result = find("We use role-based access control and an API endpoint.")
        self.assertEqual(result[0][0], "role-based access control")
        self.assertIn("API endpoint", [item[0] for item in result])
        self.assertNotIn("access control", [item[0] for item in result])
        hint = self.mod._hym_glossary_hint(
            "Our API endpoint returns an error code. Check the request header.", "en")
        self.assertIn("API 엔드포인트", hint)
        self.assertLessEqual(hint.count(" = "), 3)
        self.assertNotIn("결제 조건", hint)
        self.assertEqual(self.mod._hym_glossary_hint("API endpoint", "ja"), "")

    def test_glossary_matches_phrases_and_not_ambiguous_words(self):
        hint = self.mod._hym_glossary_hint
        self.assertIn("주문하다", hint("They PLACED another new order.", "en"))
        self.assertIn("물건을 받을 때 결제하다", hint("They pay  on delivery.", "en"))
        self.assertIn("현금 흐름 문제", hint("We have cash-flow problems.", "en"))
        self.assertEqual(hint("Run these commands in order.", "en"), "")
        self.assertEqual(hint("They repay on delivery.", "en"), "")
        self.assertEqual(hint("They pay on delivery.", "ja"), "")

    def test_business_idiom_guidance_uses_only_current_utterance(self):
        pick = self.mod._hym_current_text_guidance
        current = "And we appreciate your business, Andrea. It works both ways."
        guidance = pick(current, "en")
        self.assertIn("mutual benefit", guidance)
        self.assertNotIn("payment terms", guidance)
        self.assertEqual(pick("This program works both ways.", "en"), "")
        self.assertEqual(pick("この問題を解決できます。", "ja"), "")
        self.assertIn(
            "customer's patronage",
            pick("We appreciate your business, Andrea.", "en")
        )
        self.assertIn("watch for", pick("I'll keep an eye out for it.", "en"))

    def test_meaning_guidance_flags_uncertainty_and_exact_scope(self):
        hint = self.mod._hym_meaning_guidance
        self.assertIn("stated risk", hint("There is a risk that the meeting could run late."))
        self.assertIn("exact scope", hint("Only the night shift is affected."))
        self.assertIn("경영진", hint("The management team prepared a charter."))
        self.assertEqual(hint("The device management team restarted the service."), "")
        self.assertEqual(hint("Please bring the report."), "")

    def test_translation_input_keeps_the_risk_clause_as_a_statement(self):
        clarify = self.mod._clarify_english_meaning
        self.assertEqual(
            clarify("The risk is that we all work in the same way. Think the same and see the world."),
            "The risk is that we all work in the same way, think the same and see the world.",
        )
        instruction = "We all work in the same way. Think the same and see the world."
        self.assertEqual(clarify(instruction), instruction)

    def test_translation_input_clarifies_only_grounded_groups_and_events(self):
        clarify = self.mod._clarify_english_meaning
        self.assertEqual(clarify("Some team members might need help."),
                         "A portion of the team members might need help.")
        source = "We can hold a meeting with staff. Before that, send the agenda."
        self.assertEqual(clarify(source),
                         "We can hold a meeting with staff. Before the meeting, send the agenda.")
        for ambiguous in ("Before that, send it to them.", "Can you give me some time?",
                          "Some users' devices have a patch.", "We can schedule a meeting. Before that, ask Lee."):
            with self.subTest(ambiguous=ambiguous):
                self.assertEqual(clarify(ambiguous), ambiguous)

    def test_network_diagnostics_keep_terms_and_test_conditions(self):
        source = ("We'll collect logs with ZPA inspection enabled. "
                  "In the second test, SSL inspection was disabled.")
        hint = self.mod._hym_glossary_hint(source, "en")
        self.assertIn("SSL inspection = SSL 검사", hint)
        self.assertIn("collect logs = 로그를 수집하다", hint)
        guidance = self.mod._hym_current_text_guidance(source, "en")
        self.assertIn("the feature and its enabled, disabled, or bypassed state", guidance)
        self.assertIn("test plans separate from measured results", guidance)
        self.assertEqual(self.mod._hym_current_text_guidance(
            "This feature is disabled.", "en"), "")

    def test_application_segment_repair_does_not_change_a_real_section(self):
        repair = self.mod._repair_clear_korean_idiom_mistranslations
        self.assertEqual(
            repair("Open the application segment.", "애플리케이션 섹션을 여세요.", "en"),
            "애플리케이션 세그먼트를 여세요.",
        )
        korean = "애플리케이션 섹션에서 애플리케이션 세그먼트를 찾으세요."
        self.assertEqual(repair(
            "Find the application segment in the application section.", korean, "en"),
            korean,
        )

    def test_inspection_switch_shorthand_preserves_targets(self):
        expand = self.mod._expand_inspection_switch_states
        self.assertEqual(
            expand("ZPA inspection on and ZIA inspection off, it was still slow."),
            "ZPA inspection enabled and ZIA inspection disabled, it was still slow.",
        )
        text = "We ran SSL inspection on the test laptop."
        self.assertEqual(expand(text), text)

    def test_workplace_charter_and_british_council_terms(self):
        repair = self.mod._repair_clear_korean_idiom_mistranslations
        self.assertEqual(repair("That's a British Council recording.",
                                "영국 문화재단에서 제작한 녹음이에요.", "en"),
                         "영국문화원에서 제작한 녹음이에요.")
        self.assertEqual(repair("Let's write a workplace charter.",
                                "직장 규정서를 작성합시다.", "en"),
                         "직장 내 공동 행동 원칙을 작성합시다.")

    def test_business_hint_does_not_include_prior_speech_or_modify_source(self):
        backend = self.mod.HyMT2Backend("unused")
        backend.port = 14811
        backend.process = mock.MagicMock()
        backend.process.poll.return_value = None
        response = mock.MagicMock()
        response.read.return_value = json.dumps({
            "choices": [{"message": {"content": "서로에게 도움이 됩니다."}}]
        }).encode("utf-8")
        manager = mock.MagicMock()
        manager.__enter__.return_value = response
        prompts = []

        def record(req, **kwargs):
            prompts.append(json.loads(req.data)["messages"][0]["content"])
            return manager

        prior = "Please extend the payment terms to 60 days."
        present = "We appreciate your business, Andrea. It works both ways."
        with mock.patch.object(self.mod.urlrequest, "urlopen", side_effect=record):
            backend.translate(prior, "en")
            backend.translate(present, "en")
        self.assertEqual(len(prompts), 2)
        self.assertTrue(prompts[1].endswith(present))
        self.assertIn("mutual benefit", prompts[1])
        self.assertNotIn(prior, prompts[1])
        self.assertNotIn("PREVIOUS (context only)", prompts[1])

    def test_never_sends_previous_utterance_after_sequential_translations(self):
        """Regression: v0.6.23 repeated old Korean lines instead of translating CURRENT."""
        backend = self.mod.HyMT2Backend("unused")
        backend.port = 14811
        backend.process = mock.MagicMock()
        backend.process.poll.return_value = None
        response = mock.MagicMock()
        response.read.return_value = json.dumps({
            "choices": [{"message": {"content": "결제 기한을 60일로 연장해 주세요."}}]
        }).encode("utf-8")
        manager = mock.MagicMock()
        manager.__enter__.return_value = response
        prompts = []

        def record(req, **kwargs):
            prompts.append(json.loads(req.data)["messages"][0]["content"])
            return manager

        lines = (
            "I'm calling about the invoice and payment terms.",
            "Extend the payment terms to 60 days.",
            "I'm not sure if I can do that, Andrea.",
            "Yes, I think we can make an exception this time.",
            "Sure, no problem. We're happy to help you.",
            "I'll keep an eye out for it.",
        )
        with mock.patch.object(self.mod.urlrequest, "urlopen", side_effect=record):
            for utterance in lines:
                backend.translate(utterance, "en")
        self.assertEqual(len(prompts), len(lines))
        for index, utterance in enumerate(lines):
            with self.subTest(index=index):
                self.assertTrue(prompts[index].endswith(utterance))
                self.assertNotIn("PREVIOUS", prompts[index])
                self.assertNotIn("CURRENT (translate", prompts[index])
                for other_index, other in enumerate(lines):
                    if index != other_index:
                        self.assertNotIn(other, prompts[index])
        self.assertFalse(hasattr(backend, "_source_context"))

    def test_switching_languages_does_not_share_older_text(self):
        backend = self.mod.HyMT2Backend("unused")
        backend.port = 14811
        backend.process = mock.MagicMock()
        backend.process.poll.return_value = None
        response = mock.MagicMock()
        response.read.return_value = json.dumps({
            "choices": [{"message": {"content": "ありがとうございます"}}]
        }).encode("utf-8")
        manager = mock.MagicMock()
        manager.__enter__.return_value = response
        with mock.patch.object(self.mod.urlrequest, "urlopen", return_value=manager) as opened:
            backend.translate("Thank you for your business.", "en")
            backend.translate("ありがとうございます。", "ja")
        japanese_prompt = json.loads(opened.call_args.args[0].data)["messages"][0]["content"]
        self.assertNotIn("Thank you for your business.", japanese_prompt)
        self.assertTrue(japanese_prompt.endswith("ありがとうございます。"))
        backend.stop()

    def test_failed_utterance_is_not_passed_to_next_request(self):
        backend = self.mod.HyMT2Backend("unused")
        backend.port = 14811
        backend.process = mock.MagicMock()
        backend.process.poll.return_value = None
        response = mock.MagicMock()
        response.read.return_value = b'{"choices":[{"message":{"content":""}}]}'
        manager = mock.MagicMock()
        manager.__enter__.return_value = response
        with mock.patch.object(self.mod.urlrequest, "urlopen", return_value=manager):
            with self.assertRaisesRegex(RuntimeError, "비어"):
                backend.translate("Unrecognized prior phrase.", "en")
        response.read.return_value = json.dumps({
            "choices": [{"message": {"content": "예외를 허용할 수 있습니다."}}]
        }).encode("utf-8")
        with mock.patch.object(self.mod.urlrequest, "urlopen", return_value=manager) as opened:
            backend.translate("We can make an exception this time.", "en")
        next_prompt = json.loads(opened.call_args.args[0].data)["messages"][0]["content"]
        self.assertNotIn("Unrecognized prior phrase.", next_prompt)
        self.assertTrue(next_prompt.endswith("We can make an exception this time."))

    def test_summary_uses_local_backend_and_only_current_korean_passage(self):
        backend = self.mod.HyMT2Backend("unused")
        backend.port = 14811
        backend.process = mock.MagicMock()
        backend.process.poll.return_value = None
        response = mock.MagicMock()
        response.read.return_value = json.dumps({
            "choices": [{"message": {"content": "핵심 내용: 결제 기한을 60일로 연장."}}]
        }, ensure_ascii=False).encode("utf-8")
        manager = mock.MagicMock()
        manager.__enter__.return_value = response
        with mock.patch.object(self.mod.urlrequest, "urlopen", return_value=manager) as opened:
            result = backend.summarize_korean("결제 기한을 60일로 연장하기로 했습니다.")
        self.assertIn("60일", result)
        prompt = json.loads(opened.call_args.args[0].data)["messages"][0]["content"]
        self.assertIn("요약", prompt)
        self.assertIn("없는 내용을 추측하거나 만들어 내지 마세요", prompt)
        self.assertIn("결제 기한을 60일로 연장하기로 했습니다.", prompt)
        self.assertNotIn("PREVIOUS", prompt)

    def test_summary_prompt_preserves_proposal_vs_confirmed_and_order_details(self):
        backend = self.mod.HyMT2Backend("unused")
        backend.port = 14811
        backend.process = mock.MagicMock()
        backend.process.poll.return_value = None
        response = mock.MagicMock()
        response.read.return_value = json.dumps({
            "choices": [{"message": {"content": "결정/협의 상태: 60일 연장 잠정 동의"}}]
        }, ensure_ascii=False).encode("utf-8")
        manager = mock.MagicMock()
        manager.__enter__.return_value = response
        with mock.patch.object(self.mod.urlrequest, "urlopen", return_value=manager) as opened:
            backend.summarize_korean(
                "기존 30일 결제 기한을 60일로 연장 요청. 이번에는 예외를 허용할 수 있을 것 같아요.",
                evidence="신규 주문은 지난번과 같은 규모. 신규 주문서를 이메일로 보내겠습니다.",
            )
        prompt = json.loads(opened.call_args.args[0].data)["messages"][0]["content"]
        self.assertIn("잠정 수락", prompt)
        self.assertIn("최종 승인", prompt)
        self.assertIn("신규 주문", prompt)
        self.assertIn("후속 조치", prompt)
        self.assertIn("지난번과 같은 규모", prompt)
        self.assertIn("30일", prompt)
        self.assertNotIn("PREVIOUS", prompt)

    def test_literal_idiom_fix_does_not_touch_bidirectional_software(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        self.assertEqual(
            fix("This program works both ways. Thanks!",
                "양방향으로 작동해요.", "en"),
            "양방향으로 작동해요.",
        )
        self.assertEqual(
            fix("And we appreciate your business, Andrea.",
                "그리고 당신의 고객님의 지원에 감사드립니다, 안드레아.", "en"),
            "그리고 거래해 주셔서 감사합니다, 안드레아.",
        )
        self.assertEqual(
            fix("Thanks. I'll keep an eye out for it.",
                "고마워요. 그걸 기대하며 주의를 기울이겠습니다.", "en"),
            "고마워요. 소식 기다릴게요.",
        )

    def test_invoice_and_payment_term_guidance_is_source_gated(self):
        hint = self.mod._hym_current_text_guidance
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        self.assertIn(
            "청구서",
            hint("I'm calling about the invoice and the payment terms.", "en"),
        )
        self.assertIn(
            "payment deadline",
            hint("I need an extension on the payment terms.", "en"),
        )
        self.assertEqual(
            fix("The invoice and payment terms arrived.",
                "영수증과 결제 조건이 도착했습니다.", "en"),
            "청구서와 결제 조건이 도착했습니다.",
        )
        # A sentence mentioning both should never replace the actual receipt.
        self.assertEqual(
            fix("The invoice and the receipt arrived.",
                "청구서와 영수증이 도착했습니다.", "en"),
            "청구서와 영수증이 도착했습니다.",
        )
        self.assertEqual(
            fix("This is your receipt.", "영수증입니다.", "en"),
            "영수증입니다.",
        )
        self.assertEqual(
            fix("The invoice arrived.", "영수증입니다.", "ja"),
            "영수증입니다.",
        )

    def test_spoken_business_idiom_variants_from_live_capture(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        self.assertEqual(
            fix("It works both ways.", "양방향으로 잘 작동해요.", "en"),
            "서로에게 도움이 되는 일이에요.",
        )
        self.assertEqual(
            fix("And I'll email you the new order. Thanks. I'll keep an eye out for it.",
                "새 주문 내용을 이메일로 보낼게요. 고마워요. 그걸 기대하며 지켜볼게요.", "en"),
            "새 주문 내용을 이메일로 보낼게요. 고마워요. 메일이 오면 확인할게요.",
        )
        self.assertEqual(
            fix("This machine works both ways.", "양방향으로 잘 작동해요.", "en"),
            "양방향으로 잘 작동해요.",
        )

    def test_business_request_roles_and_proper_name_are_preserved(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        hint = self.mod._hym_current_text_guidance
        self.assertEqual(
            fix("I need a favor. A favor?",
                "도와줄 일이 있어요. 도와주시는 거예요?", "en"),
            "부탁 하나 드리고 싶어요. 부탁이라고요?",
        )
        self.assertEqual(
            fix("From Red Band.", "빨간 밴드에서 전화했어요.", "en"),
            "레드 밴드에서 전화했어요.",
        )
        self.assertEqual(
            fix("The red band is broken.", "빨간 밴드가 고장 났어요.", "en"),
            "빨간 밴드가 고장 났어요.",
        )
        self.assertIn("request for help", hint("I need a favor.", "en"))

    def test_long_business_dialogue_translation_repairs_only_source_supported_meanings(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        source = ("That's great, Junko. We appreciate your business, Andrea. "
                  "It works both ways. Thanks again.")
        korean = ("정말 좋네요, 준코. 우리도 당신의 비즈니스에 감사하죠, 안드레아. "
                  "이건 양방향으로 작동하는 관계예요. 다시 한번 감사합니다.")
        output = fix(source, korean, "en")
        self.assertIn("거래해 주셔서 감사합니다", output)
        self.assertIn("서로에게 도움이 되는 관계예요", output)
        self.assertNotIn("양방향으로 작동", output)

    def test_quoted_favor_reply_does_not_duplicate_request(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        self.assertEqual(
            fix("I need a favor. A favor?",
                "부탁 하나 드리고 싶어요. 부탁 하나 드리고 싶어요?", "en"),
            "부탁 하나 드리고 싶어요. 부탁이라고요?",
        )
        self.assertEqual(
            fix("The machine works both ways.",
                "이건 양방향으로 작동하는 관계예요.", "en"),
            "이건 양방향으로 작동하는 관계예요.",
        )

    def test_unsupported_language_does_not_send_requests(self):
        backend = self.mod.HyMT2Backend("unused")
        with self.assertRaisesRegex(RuntimeError, "영어 또는 일본어"):
            backend.translate("Bonjour", "fr")

    def test_server_shutdown_terminates_owned_process(self):
        backend = self.mod.HyMT2Backend("unused")
        backend.process = mock.MagicMock()
        backend.process.poll.return_value = None
        backend.log = mock.MagicMock()
        backend.stop()
        self.assertIsNone(backend.process)
        self.assertIsNone(backend.port)

    def test_live_translator_option_and_install_are_explicit(self):
        text = (ROOT / "app_core.py").read_text(encoding="utf-8")
        self.assertIn('value="hymt"', text)
        self.assertIn('text="선택 모델 설치"', text)
        self.assertIn('command=self.install_hymt', text)
        self.assertIn('messagebox.askyesno(', text)
        self.assertIn('HyMT2Backend(', text)
        self.assertIn('hy_backend.stop()', text)
        self.assertIn('quality_mode=(engine in ("argos", "hymt"))', text)
        self.assertIn('if engine == "google":', text)


    def test_conservative_korean_idiom_repair(self):
        fix = self.mod._repair_clear_korean_idiom_mistranslations
        self.assertEqual(
            fix("We appreciate your business, Andrea.",
                "여러분의 고객이 되어주셔서 감사합니다.", "en"),
            "거래해 주셔서 감사합니다.",
        )
        self.assertEqual(
            fix("It works both ways. Thanks again, Junko.",
                "양방으로 작동해요. 다시 한번 고마워요.", "en"),
            "서로에게 도움이 되는 일이에요. 다시 한번 고마워요.",
        )
        self.assertEqual(
            fix("I'll email you the new order. I'll keep an eye out for it.",
                "새 주문을 이메일로 보낼게요. 그걸 잘 지켜보겠습니다.", "en"),
            "새 주문을 이메일로 보낼게요. 메일이 오면 확인할게요.",
        )
        self.assertEqual(
            fix("It works both ways.", "양방향으로 작동해요.", "en"),
            "서로에게 도움이 되는 일이에요.",
        )
        self.assertEqual(
            fix("This program works both ways. Thanks!",
                "양방으로 작동해요.", "en"),
            "양방으로 작동해요.",
        )
        self.assertEqual(
            fix("We appreciate your business.", "거래해 주셔서 고맙습니다.", "en"),
            "거래해 주셔서 고맙습니다.",
        )
        self.assertEqual(
            fix("We appreciate your business.", "여러분의 고객이 되어주셔서 감사합니다.", "ja"),
            "여러분의 고객이 되어주셔서 감사합니다.",
        )


if __name__ == "__main__":
    unittest.main()
