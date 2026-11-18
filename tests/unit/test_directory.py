import json

import pytest

from src.assistant import directory

MEDICAL = [
    {"type_name": "طبيب خاص", "name": "سارة علي", "specialty": "نسائية وتوليد", "sub_specialty": "نسائية وتوليد",
     "governorate": "غرب عمان", "area": "الشميساني", "address": "الشميساني - بجانب المستشفى التخصصي", "phone": "065000001"},
    {"type_name": "طبيب خاص", "name": "ليلى حسن", "specialty": "نسائية وتوليد", "sub_specialty": "نسائية وتوليد",
     "governorate": "مادبا", "area": "مادبا", "address": "مادبا - شارع الملك / عمان - الشميساني", "phone": "053000002"},
    {"type_name": "طبيب خاص", "name": "عمر يوسف", "specialty": "انف / أذن / حنجرة", "sub_specialty": "انف / أذن / حنجرة",
     "governorate": "غرب عمان", "area": "خلدا", "address": "خلدا - شارع وصفي التل", "phone": "065000003"},
    {"type_name": "طبيب خاص", "name": "رنا سمير", "specialty": "نسائية وتوليد", "sub_specialty": "نسائية وتوليد",
     "governorate": "غرب عمان", "area": "خلدا", "address": "خلدا", "phone": "065000004"},
    {"type_name": "صيدليات", "name": "صيدلية الشفاء", "specialty": "عام", "sub_specialty": "عام",
     "governorate": "غرب عمان", "area": "الشميساني", "address": "الشميساني", "phone": "065000005"},
]
OFFICES = [
    {"bur_ser": 7, "name": "مكتب المساحة الحديثة", "classification": "مكتب هندسي", "governorate": "اربد",
     "address": "اربد - شارع الجامعة", "tel_no": "27000001", "mob_no": "0790000001",
     "specializations": "هـ.المساحه,\nهندسـه انشائيـة,"},
]


@pytest.fixture(autouse=True)
def _directories(tmp_path, monkeypatch):
    med, off = tmp_path / "medical.json", tmp_path / "offices.json"
    med.write_text(json.dumps(MEDICAL, ensure_ascii=False), encoding="utf-8")
    off.write_text(json.dumps(OFFICES, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(directory, "MEDICAL_FILE", med)
    monkeypatch.setattr(directory, "OFFICES_FILE", off)
    directory._cache.clear()


@pytest.mark.unit
class TestDirectory:
    def test_specialty_in_area_prefers_registered_area(self):
        res = directory.search({"kind": "medical", "specialty": "نسائية وتوليد", "area": "الشميساني"})
        assert [r["name"] for r in res["records"]] == ["سارة علي"]
        assert res["scope"] == "area"

    def test_reply_lists_records_with_phone_and_source(self):
        found = directory.lookup({"kind": "medical", "specialty": "نسائية وتوليد", "area": "منطقة الشميساني"})
        assert "د. سارة علي" in found["answer"] and "065000001" in found["answer"]
        assert "دليل الشبكة الطبية المعتمدة" in found["answer"]
        assert "أنف" not in found["answer"]

    def test_area_without_match_widens_to_its_governorate(self):
        res = directory.search({"kind": "medical", "specialty": "انف / أذن / حنجرة", "area": "الشميساني"})
        assert res["scope"] == "governorate" and [r["name"] for r in res["records"]] == ["عمر يوسف"]

    def test_type_and_name_lookup(self):
        assert directory.search({"kind": "medical", "provider_type": "صيدليات"})["records"][0]["name"] == "صيدلية الشفاء"
        assert directory.search({"kind": "medical", "name": "رنا"})["records"][0]["area"] == "خلدا"

    def test_office_specialty_matches_abbreviated_spelling(self):
        res = directory.search({"kind": "office", "specialty": "مساحة", "area": "إربد"})
        assert [r["bur_ser"] for r in res["records"]] == [7]

    def test_misspelled_area_and_specialty_resolve_to_directory_names(self):
        res = directory.search({"kind": "medical", "specialty": "نسائيه و توليد", "area": "الشمساني"})
        assert res["request"]["area"] == "الشميساني" and res["request"]["specialty"] == "نسائية وتوليد"
        assert [r["name"] for r in res["records"]] == ["سارة علي"]
        assert directory.search({"kind": "medical", "specialty": "نسائية", "area": "خلدة"})["records"][0]["name"] == "رنا سمير"

    def test_misspelled_name_falls_back_to_closest_spelling(self):
        found = directory.lookup({"kind": "medical", "name": "ساره عالي"})
        assert "د. سارة علي" in found["answer"] and "أقرب النتائج" in found["answer"]

    def test_count_question_counts_by_registered_place(self):
        found = directory.lookup({"kind": "medical", "specialty": "نسائية وتوليد", "area": "خلدا", "count_only": True})
        assert "*1*" in found["answer"] and "رنا" not in found["answer"]

    def test_missing_directory_returns_none(self, monkeypatch, tmp_path):
        monkeypatch.setattr(directory, "MEDICAL_FILE", tmp_path / "absent.json")
        assert directory.lookup({"kind": "medical", "specialty": "نسائية وتوليد"}) is None

    def test_vocabulary_lists_categories(self):
        vocab = directory.vocabulary()
        assert "نسائية وتوليد" in vocab["specialties"] and "عام" not in vocab["specialties"]
        assert vocab["office_classifications"] == ["مكتب هندسي"]
