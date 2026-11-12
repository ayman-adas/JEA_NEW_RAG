"""Unit tests for JEA external sync, cron jobs, and agent search tools."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import cron_sync_offices
from src.core.cronjob import CoreCronScheduler, sync_external_knowledge_task
from src.services.jea_sync_service import JeaDataSyncService


# Sample Mock Data
MOCK_OFFICES_RAW = {
    "Table": [
        {
            "BUR_SER": 101,
            "A_BUR_NAME": "مكتب دار الهندسة والاستشارات الفنية",
            "BCLASS": "مكتب استشاري",
            "BCAT": 1,
            "PROV": "عمان",
            "ADDRESS": "الشميساني - شارع الثقافة",
            "TEL_NO": "065600000",
            "MOB_NO": "0790000001",
            "EMAIL": "info@dar-eng.com",
            "SPECIALES": "هندسة مدنية، عمارة، كهروميكانيك",
        },
        {
            "BUR_SER": 202,
            "A_BUR_NAME": "مكتب الشمال للهندسة والتصميم",
            "BCLASS": "مكتب هندسي",
            "BCAT": 2,
            "PROV": "إربد",
            "ADDRESS": "شارع الجامعة",
            "TEL_NO": "027200000",
            "MOB_NO": "0790000002",
            "EMAIL": "north@eng.jo",
            "SPECIALES": "هندسة إنشائية ومساحة",
        },
    ]
}

MOCK_MEDICAL_RAW = {
    "Table": [
        {
            "HOSPITAL_NO": 501,
            "HOSPITAL_TYPE_NAME": "مستشفى",
            "HOSPITAL_NAME": "مستشفى الأمل التخصصي",
            "SPECIALTY_NAME": "باطنية وجراحة عامة",
            "SUB_SPECIALTY_NAME": "قلب وأوعية دموية",
            "GOVERNORATE_NAME": "عمان",
            "AREA_NAME": "الدوار الخامس",
            "ADDRESS": "شارع زهران",
            "CLINIC_PHONE": "065900000",
        },
        {
            "HOSPITAL_NO": 502,
            "HOSPITAL_TYPE_NAME": "مركز أشعة ومختبر",
            "HOSPITAL_NAME": "مختبرات النخبة الطبية",
            "SPECIALTY_NAME": "مختبرات وتحاليل طبية",
            "SUB_SPECIALTY_NAME": "فحوصات شاملة",
            "GOVERNORATE_NAME": "إربد",
            "AREA_NAME": "الحصن",
            "ADDRESS": "قرب إشارة الحصن",
            "CLINIC_PHONE": "027100000",
        },
    ]
}


@pytest.mark.unit
class TestJeaFetchApis:
    """Test fetching and normalizing external JEA data."""

    @patch("requests.Session.get")
    def test_fetch_engineering_offices_success(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = MOCK_OFFICES_RAW
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        offices = cron_sync_offices.fetch_engineering_offices_api()
        assert len(offices) == 2
        assert offices[0]["bur_ser"] == 101
        assert "دار الهندسة" in offices[0]["name"]
        assert offices[0]["governorate"] == "عمان"
        assert offices[0]["classification"] == "مكتب استشاري"
        assert offices[1]["bur_ser"] == 202
        assert offices[1]["governorate"] == "إربد"

    @patch("requests.Session.get")
    def test_fetch_medical_network_success(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = MOCK_MEDICAL_RAW
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        service = JeaDataSyncService()
        medical = service.fetch_medical_network()
        assert len(medical) == 2
        assert medical[0]["hospital_no"] == 501
        assert "الأمل" in medical[0]["name"]
        assert medical[0]["governorate"] == "عمان"
        assert medical[0]["type_name"] == "مستشفى"
        assert medical[1]["hospital_no"] == 502
        assert medical[1]["governorate"] == "إربد"


@pytest.mark.unit
class TestMarkdownGenerators:
    """Test Markdown document generation for RAG knowledge base."""

    def test_generate_offices_markdown(self):
        offices = [
            {
                "bur_ser": 101,
                "name": "مكتب التجربة الهندسية",
                "classification": "مكتب استشاري",
                "governorate": "عمان",
                "tel_no": "065000000",
                "mob_no": "0790000000",
                "specializations": "إنشائي، معماري",
            }
        ]
        md = cron_sync_offices.generate_offices_markdown(offices)
        assert "# دليل المكاتب والشركات الهندسية المعتمدة" in md
        assert "إجمالي المكاتب والشركات الهندسية المعتمدة:" in md
        assert "عمان" in md
        assert "مكتب استشاري" in md
        assert "مكتب التجربة الهندسية" in md
        assert "065000000" in md

    def test_generate_medical_markdown(self):
        medical = [
            {
                "hospital_no": 1,
                "type_name": "مستشفى",
                "name": "مستشفى الاستقلال",
                "specialty": "جراحة عامة",
                "sub_specialty": "باطنية",
                "governorate": "عمان",
                "area": "الشميساني",
                "address": "شارع الاستقلال",
                "phone": "065600000",
            }
        ]
        md = JeaDataSyncService.generate_medical_markdown(medical)
        assert "# دليل الشبكة الطبية المعتمدة" in md
        assert "إجمالي الجهات الطبية المعتمدة" in md
        assert "مستشفى" in md
        assert "عمان" in md
        assert "تعليمات استخدام الشبكة الطبية" in md
        assert "065000900" in md


@pytest.mark.unit
class TestChangeDetectionAndHash:
    """Test smart change detection using SHA-256."""

    @patch("cron_sync_offices.fetch_engineering_offices_api")
    @patch("cron_sync_offices.reindex_document")
    def test_sync_offices_skips_when_unchanged(self, mock_reindex, mock_fetch, tmp_path):
        normalized = [
            {
                "bur_ser": 1,
                "name": "مكتب فحص",
                "classification": "مكتب",
                "governorate": "عمان",
                "tel_no": "123",
                "specializations": "عام",
            }
        ]
        mock_fetch.return_value = normalized

        # Setup temporary cache directory
        with patch("cron_sync_offices.SYNC_CACHE_DIR", tmp_path), patch(
            "cron_sync_offices.TEXTS_DIR", tmp_path
        ):
            # First sync: changes detected -> reindex called
            cron_sync_offices.sync_offices()
            assert mock_reindex.call_count == 1
            assert (tmp_path / "offices_hash.txt").exists()
            assert (tmp_path / "دليل_المكاتب_الهندسية_المعتمدة.md").exists()

            # Second sync: identical data -> hash matches -> reindex SKIPPED
            mock_reindex.reset_mock()
            cron_sync_offices.sync_offices()
            assert mock_reindex.call_count == 0

    @patch("cron_sync_offices.fetch_engineering_offices_api")
    @patch("cron_sync_offices.reindex_document")
    def test_sync_offices_reindexes_when_changed(self, mock_reindex, mock_fetch, tmp_path):
        data_v1 = [{"bur_ser": 1, "name": "مكتب قديم", "governorate": "عمان"}]
        data_v2 = [{"bur_ser": 1, "name": "مكتب جديد معدل", "governorate": "عمان"}]

        with patch("cron_sync_offices.SYNC_CACHE_DIR", tmp_path), patch(
            "cron_sync_offices.TEXTS_DIR", tmp_path
        ):
            # Version 1
            mock_fetch.return_value = data_v1
            cron_sync_offices.sync_offices()
            assert mock_reindex.call_count == 1

            # Version 2 with new name -> reindexes again
            mock_reindex.reset_mock()
            mock_fetch.return_value = data_v2
            cron_sync_offices.sync_offices()
            assert mock_reindex.call_count == 1


@pytest.mark.unit
class TestAgentSearchTools:
    """Test AI/Agent in-memory search tools for offices and medical entities."""

    def setup_method(self):
        self.service = JeaDataSyncService()
        self.sample_offices = [
            {
                "bur_ser": 10,
                "name": "مكتب الميدان للاستشارات الهندسية",
                "classification": "مكتب استشاري",
                "governorate": "عمان",
                "specializations": "هندسة معمارية وتخطيط مدن",
                "tel_no": "065551111",
            },
            {
                "bur_ser": 20,
                "name": "شركة الروابي للهندسة والمقاولات",
                "classification": "مكتب هندسي",
                "governorate": "إربد",
                "specializations": "هندسة مدنية وجسور",
                "tel_no": "027772222",
            },
            {
                "bur_ser": 30,
                "name": "مكتب البلقاء للتصميم",
                "classification": "مهندس رأي",
                "governorate": "البلقاء",
                "specializations": "كهروميكانيك وطاقة",
                "tel_no": "053333333",
            },
        ]
        self.sample_medical = [
            {
                "hospital_no": 1,
                "name": "عيادات الشفاء التخصصية",
                "type_name": "عيادة",
                "specialty": "أمراض باطنية",
                "sub_specialty": "سكر وغدد",
                "governorate": "عمان",
                "area": "الصويفية",
                "phone": "065800000",
            },
            {
                "hospital_no": 2,
                "name": "مستشفى ابن سينا",
                "type_name": "مستشفى",
                "specialty": "جراحة عظام",
                "sub_specialty": "مفاصل",
                "governorate": "إربد",
                "area": "الحي الشرقي",
                "phone": "027200000",
            },
        ]

    def test_search_offices_by_name(self):
        with patch.object(self.service, "_load_json", return_value=self.sample_offices):
            res = self.service.search_engineering_offices(query="الميدان")
            assert len(res) == 1
            assert res[0]["bur_ser"] == 10

    def test_search_offices_by_governorate(self):
        with patch.object(self.service, "_load_json", return_value=self.sample_offices):
            res = self.service.search_engineering_offices(governorate="إربد")
            assert len(res) == 1
            assert res[0]["bur_ser"] == 20

    def test_search_offices_by_specialty_keyword(self):
        with patch.object(self.service, "_load_json", return_value=self.sample_offices):
            res = self.service.search_engineering_offices(query="طاقة")
            assert len(res) == 1
            assert res[0]["bur_ser"] == 30

    def test_search_offices_limit(self):
        with patch.object(self.service, "_load_json", return_value=self.sample_offices):
            res = self.service.search_engineering_offices(query="", limit=2)
            assert len(res) == 2

    def test_search_medical_by_specialty(self):
        with patch.object(self.service, "_load_json", return_value=self.sample_medical):
            res = self.service.search_medical_network(specialty="باطنية")
            assert len(res) == 1
            assert res[0]["hospital_no"] == 1

    def test_search_medical_by_governorate(self):
        with patch.object(self.service, "_load_json", return_value=self.sample_medical):
            res = self.service.search_medical_network(governorate="إربد")
            assert len(res) == 1
            assert res[0]["hospital_no"] == 2

    def test_search_medical_by_type(self):
        with patch.object(self.service, "_load_json", return_value=self.sample_medical):
            res = self.service.search_medical_network(type_name="مستشفى")
            assert len(res) == 1
            assert res[0]["name"] == "مستشفى ابن سينا"


@pytest.mark.unit
class TestCronCliExecution:
    """Test standalone cron CLI argument handling."""

    @patch("cron_sync_offices.sync_offices")
    @patch("cron_sync_offices.sync_medical")
    def test_cli_default_syncs_offices_only(self, mock_med, mock_off):
        with patch("sys.argv", ["cron_sync_offices.py"]):
            cron_sync_offices.main()
            assert mock_off.call_count == 1
            assert mock_med.call_count == 0

    @patch("cron_sync_offices.sync_offices")
    @patch("cron_sync_offices.sync_medical")
    def test_cli_all_syncs_both(self, mock_med, mock_off):
        with patch("sys.argv", ["cron_sync_offices.py", "--all"]):
            cron_sync_offices.main()
            assert mock_off.call_count == 1
            assert mock_med.call_count == 1

    @patch("cron_sync_offices.sync_offices")
    @patch("cron_sync_offices.sync_medical")
    def test_cli_medical_only(self, mock_med, mock_off):
        with patch("sys.argv", ["cron_sync_offices.py", "--medical"]):
            cron_sync_offices.main()
            assert mock_off.call_count == 0
            assert mock_med.call_count == 1


@pytest.mark.unit
class TestCoreSchedulerSyncTask:
    """Test core cronjob scheduler integration."""

    def test_sync_external_data_task_execution(self):
        with patch("src.services.jea_sync_service.JeaDataSyncService.sync_all_if_changed") as mock_sync:
            mock_sync.return_value = {
                "status": "success",
                "offices_count": 1351,
                "medical_count": 3081,
                "offices_changed": False,
                "medical_changed": False,
            }
            res = sync_external_knowledge_task()
            assert res["status"] == "success"
            assert res["offices_count"] == 1351
            assert res["medical_count"] == 3081
            assert res["offices_changed"] is False


@pytest.mark.unit
class TestRAGChunkingCompatibility:
    """Verify that generated markdown files are cleanly chunked for RAG retrieval."""

    def test_offices_markdown_chunking(self):
        from src.kb_ingestor.ingestion import TextChunker

        offices = [
            {
                "bur_ser": i,
                "name": f"مكتب هندسي رقم {i}",
                "classification": "مكتب استشاري",
                "governorate": "عمان",
                "tel_no": f"0650000{i:02d}",
                "specializations": "إنشائي، معماري",
            }
            for i in range(1, 30)
        ]
        md_text = cron_sync_offices.generate_offices_markdown(offices)
        doc = {
            "source_id": "test_offices",
            "file_name": "دليل_المكاتب_الهندسية_المعتمدة.md",
            "full_text": md_text,
            "source_type": "text",
        }
        chunker = TextChunker()
        chunks = chunker.chunk_text(doc)
        assert len(chunks) >= 1
        for chunk in chunks:
            assert "text" in chunk
            assert len(chunk["text"].strip()) > 0
            assert chunk["file_name"] == "دليل_المكاتب_الهندسية_المعتمدة.md"

