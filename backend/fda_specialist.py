"""
FDA Specialist (v2)
Inherits from BaseSpecialist. Uses ClinicalTrials.gov public API.
"""

import logging, sqlite3, threading, time
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional
import requests
from specialist_base import BaseSpecialist, SpecialistSignal

logger = logging.getLogger(__name__)
DB_PATH = Path(__file__).parent.parent / "logs" / "market_memory.db"

INDICATION_BASE_RATES = {
    "oncology": 0.82, "cancer": 0.82, "tumor": 0.82, "leukemia": 0.85,
    "lymphoma": 0.83, "breast cancer": 0.80, "lung cancer": 0.79,
    "melanoma": 0.83, "myeloma": 0.84, "sarcoma": 0.78,
    "rare disease": 0.88, "orphan": 0.88, "rare": 0.84, "ultra-rare": 0.91,
    "infectious": 0.76, "antiviral": 0.74, "antibiotic": 0.72,
    "hiv": 0.85, "covid": 0.80, "rsv": 0.78, "flu": 0.75,
    "hepatitis": 0.79, "fungal": 0.71,
    "alzheimer": 0.52, "parkinson": 0.63, "depression": 0.58,
    "schizophrenia": 0.60, "cns": 0.58, "neurological": 0.62,
    "bipolar": 0.61, "anxiety": 0.60, "autism": 0.55, "epilepsy": 0.68,
    "migraine": 0.72, "multiple sclerosis": 0.73,
    "cardiovascular": 0.75, "heart failure": 0.72, "atrial fibrillation": 0.74,
    "hypertension": 0.73, "stroke": 0.70, "thrombosis": 0.74,
    "diabetes": 0.74, "obesity": 0.68, "metabolic": 0.70,
    "autoimmune": 0.72, "rheumatoid": 0.74, "psoriasis": 0.80,
    "inflammatory": 0.72, "crohn": 0.75, "colitis": 0.74, "lupus": 0.66,
    "asthma": 0.76, "copd": 0.70, "respiratory": 0.73, "pulmonary": 0.71,
    "eye": 0.79, "retinal": 0.80, "glaucoma": 0.77, "macular": 0.78,
    "default": 0.68,
}

ADCOM_ADJUSTMENTS = {
    "yes_unanimous": 1.32, "yes_majority": 1.16, "yes_narrow": 1.06,
    "no_narrow": 0.58, "no_majority": 0.33, "no_unanimous": 0.12,
    "not_held": 1.02, "unknown": 1.00,
}

SPONSOR_MULTIPLIERS = {
    "pfizer": 1.05, "merck": 1.05, "roche": 1.08, "genentech": 1.08,
    "novartis": 1.04, "abbvie": 1.06, "bristol": 1.05, "bms": 1.05,
    "johnson": 1.04, "j&j": 1.04, "eli lilly": 1.07, "lilly": 1.07,
    "astrazeneca": 1.04, "gilead": 1.10, "regeneron": 1.09,
    "moderna": 1.05, "biogen": 0.91, "sarepta": 0.88,
    "amgen": 1.06, "vertex": 1.10, "alexion": 1.08, "alnylam": 1.09,
    "default": 1.00,
}

PHASE_MODIFIERS = {
    "phase 1": 0.10, "phase 2": 0.25, "phase 3": 1.00,
    "nda": 1.00, "bla": 1.00, "snda": 0.85, "pdufa": 1.00, "default": 1.00,
}

CRL_FACTOR = 0.68


def _init_fda_tables():
    conn = sqlite3.connect(str(DB_PATH))
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS pdufa_calendar (
            drug_name TEXT, indication TEXT, sponsor TEXT, pdufa_date TEXT,
            adcom_vote TEXT DEFAULT 'unknown', adcom_date TEXT,
            application_type TEXT, priority_review INTEGER DEFAULT 0,
            breakthrough_therapy INTEGER DEFAULT 0, fast_track INTEGER DEFAULT 0,
            orphan_drug INTEGER DEFAULT 0, nct_id TEXT, phase TEXT, fetched_at TEXT,
            PRIMARY KEY (drug_name, pdufa_date)
        );
        CREATE TABLE IF NOT EXISTS fda_outcomes (
            ticker TEXT PRIMARY KEY, drug_name TEXT, indication TEXT,
            our_estimate REAL, market_implied REAL,
            actual_outcome INTEGER, outcome_label TEXT, recorded_at TEXT
        );
        CREATE TABLE IF NOT EXISTS fda_bias (
            indication_class TEXT PRIMARY KEY, n INTEGER DEFAULT 0,
            approvals INTEGER DEFAULT 0, actual_rate REAL DEFAULT 0,
            our_mean REAL DEFAULT 0, mean_error REAL DEFAULT 0,
            bias_correction REAL DEFAULT 1.0, last_updated TEXT
        );
    """)
    conn.commit()
    conn.close()


class ClinicalTrialsLookup:
    BASE = "https://clinicaltrials.gov/api/v2/studies"

    def __init__(self):
        self._cache = {}
        self._lock = threading.Lock()

    def lookup_drug(self, drug_name: str, indication: str = "") -> Optional[dict]:
        key = f"{drug_name}:{indication}".lower()
        with self._lock:
            cached = self._cache.get(key)
            if cached and time.time() - cached[1] < 3600 * 12:
                return cached[0]

        try:
            resp = requests.get(
                self.BASE,
                params={
                    "query.term": f"{drug_name} {indication}".strip(),
                    "filter.phase": "PHASE3",
                    "filter.overallStatus": "COMPLETED,ACTIVE_NOT_RECRUITING",
                    "sort": "LastUpdatePostDate:desc",
                    "pageSize": 3,
                },
                timeout=10,
            )
            resp.raise_for_status()
            studies = resp.json().get("studies", [])
            if not studies:
                result = None
            else:
                best = next(
                    (s for s in studies
                     if s.get("protocolSection", {}).get("resultsSection")),
                    studies[0]
                )
                proto = best.get("protocolSection", {})
                result = {
                    "nct_id": proto.get("identificationModule", {}).get("nctId"),
                    "phase": proto.get("designModule", {}).get("phases", ["unknown"])[0],
                    "status": proto.get("statusModule", {}).get("overallStatus"),
                    "enrollment": proto.get("designModule", {}).get("enrollmentInfo", {}).get("count"),
                    "sponsor": proto.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name"),
                    "has_results": proto.get("resultsSection") is not None,
                }
        except Exception as e:
            logger.debug(f"ClinicalTrials lookup failed for {drug_name}: {e}")
            result = None

        with self._lock:
            self._cache[key] = (result, time.time())
        return result


class FDASpecialist(BaseSpecialist):
    DOMAIN_NAME = "FDA"
    CACHE_TTL_HOURS = 4.0
    KEYWORDS = [
        "fda", "food and drug", "approves", "approval", "approved",
        "nda", "bla", "snda", "pdufa", "drug approval", "accelerated approval",
        "new drug", "biologic", "clinical trial", "phase 3", "phase iii",
        "adcom", "advisory committee", "complete response", "breakthrough therapy",
    ]

    def __init__(self):
        super().__init__()
        self.ct_lookup = ClinicalTrialsLookup()
        self._pdufa_cache: list[dict] = []
        self._pdufa_fetched = 0
        _init_fda_tables()
        threading.Thread(target=self._fetch_pdufa_calendar, daemon=True).start()

    def _fetch_pdufa_calendar(self):
        try:
            import xml.etree.ElementTree as ET
            resp = requests.get(
                "https://www.fda.gov/about-fda/contact-fda/stay-informed/"
                "rss-feeds/press-announcements/rss.xml",
                timeout=15
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            entries = []
            for item in root.iter("item"):
                title_el = item.find("title")
                pub_el = item.find("pubDate")
                if title_el is None:
                    continue
                title = title_el.text or ""
                if any(kw in title.lower() for kw in ["approv", "pdufa", "grants", "nda", "bla"]):
                    entries.append({
                        "drug_name": title[:60],
                        "indication": title,
                        "pdufa_date": pub_el.text if pub_el is not None else "",
                        "adcom_vote": "unknown",
                        "application_type": "BLA" if "biologic" in title.lower() else "NDA",
                    })
            self._pdufa_cache = entries
            self._pdufa_fetched = time.time()
            logger.info(f"FDA: loaded {len(entries)} entries from RSS")
        except Exception as e:
            logger.debug(f"FDA RSS fetch failed: {e}")

    def _find_pdufa(self, title: str) -> Optional[dict]:
        title_lower = title.lower()
        words = {w.strip("?.,") for w in title_lower.split() if len(w) > 3}
        best, best_overlap = None, 0
        for entry in self._pdufa_cache:
            e_words = {w.strip("?.,").lower() for w in (entry.get("drug_name") or "").split() if len(w) > 3}
            overlap = len(words & e_words)
            if overlap > best_overlap:
                best_overlap = overlap
                best = entry
        return best if best_overlap >= 1 else None

    def _score(self, market: dict) -> Optional[SpecialistSignal]:
        title = (market.get("title") or "").lower()
        subtitle = (market.get("subtitle") or market.get("rules_primary") or "").lower()
        full_text = title + " " + subtitle
        implied_prob = market.get("yes_ask", 2) / 100.0
        signals = []

        # 1. Indication base rate
        indication_class = "default"
        base_rate = INDICATION_BASE_RATES["default"]
        for ind, rate in INDICATION_BASE_RATES.items():
            if ind == "default":
                continue
            if ind in full_text:
                indication_class = ind
                base_rate = rate
                break
        signals.append(f"Base rate [{indication_class}]: {base_rate*100:.0f}%")

        # 2. PDUFA + days-to-decision
        pdufa = self._find_pdufa(market.get("title", ""))
        days_to_pdufa = None
        if pdufa and pdufa.get("pdufa_date"):
            try:
                from email.utils import parsedate_to_datetime
                dt = parsedate_to_datetime(pdufa["pdufa_date"]).replace(tzinfo=timezone.utc)
                days_to_pdufa = (dt - datetime.now(timezone.utc)).days
                if 0 <= days_to_pdufa <= 7:
                    signals.append(f"PDUFA decision in {days_to_pdufa}d — imminent")
            except Exception:
                pass

        # 3. ClinicalTrials.gov enrichment
        drug_guess = ""
        for sep in ["for ", "by ", "from ", "approval", "approves"]:
            if sep in title:
                drug_guess = title.split(sep)[0].strip()[-35:]
                break
        ct = self.ct_lookup.lookup_drug(drug_guess or title[:30], indication_class)

        phase_key = "default"
        if ct:
            if ct.get("has_results"):
                signals.append("Phase 3 results on ClinicalTrials.gov")
            raw_phase = (ct.get("phase") or "default").lower()
            for k in PHASE_MODIFIERS:
                if k in raw_phase:
                    phase_key = k
                    break
        phase_mod = PHASE_MODIFIERS.get(phase_key, 1.0)
        if phase_key not in ("default", "phase 3", "nda", "bla", "pdufa"):
            signals.append(f"Phase [{phase_key}]: ×{phase_mod:.2f}")

        # 4. Regulatory designations
        desig = 1.0
        if "breakthrough" in full_text: desig *= 1.12; signals.append("Breakthrough (+12%)")
        if "priority review" in full_text: desig *= 1.06; signals.append("Priority review (+6%)")
        if "orphan" in full_text: desig *= 1.08; signals.append("Orphan drug (+8%)")
        if "fast track" in full_text: desig *= 1.04; signals.append("Fast track (+4%)")

        # 5. AdCom vote
        adcom_status = pdufa.get("adcom_vote", "unknown") if pdufa else "unknown"
        if adcom_status == "unknown":
            if "voted to approve" in full_text or "recommended approval" in full_text:
                adcom_status = "yes_majority"
            elif "voted against" in full_text or "recommended against" in full_text:
                adcom_status = "no_majority"
            elif "unanimous" in full_text:
                adcom_status = "yes_unanimous" if any(w in full_text for w in ["yes","approv","for"]) else "no_unanimous"
        adcom_adj = ADCOM_ADJUSTMENTS.get(adcom_status, 1.0)
        if adcom_status not in ("unknown", "not_held"):
            signals.append(f"AdCom [{adcom_status}]: ×{adcom_adj:.2f}")

        # 6. Sponsor
        sponsor_adj = 1.0
        sponsor_name = ((pdufa or {}).get("sponsor") or (ct or {}).get("sponsor") or "").lower()
        for sponsor, mult in SPONSOR_MULTIPLIERS.items():
            if sponsor == "default": continue
            if sponsor in full_text or sponsor in sponsor_name:
                sponsor_adj = mult
                signals.append(f"Sponsor [{sponsor}]: ×{mult:.2f}")
                break

        # 7. CRL resubmission
        crl_factor = 1.0
        if any(w in full_text for w in ["resubmission", "complete response", "crl"]):
            crl_factor = CRL_FACTOR
            signals.append(f"CRL resubmission: ×{CRL_FACTOR:.2f}")

        # 8. Bias correction
        bias = self._get_bias(indication_class)
        if bias != 1.0:
            signals.append(f"Bias correction: ×{bias:.2f}")

        adjusted = max(0.05, min(0.97,
            base_rate * phase_mod * desig * adcom_adj * sponsor_adj * crl_factor * bias
        ))
        mult = max(0.3, min(4.0, adjusted / max(implied_prob, 0.005)))

        data_pts = sum([
            adcom_status not in ("unknown",),
            pdufa is not None,
            indication_class != "default",
            ct is not None,
            sponsor_adj != 1.0,
        ])
        confidence = "high" if data_pts >= 3 else "medium" if data_pts >= 2 else "low"

        signals.append(f"FDA: {adjusted*100:.1f}% vs mkt {implied_prob*100:.1f}% (×{mult:.2f})")

        return SpecialistSignal(
            specialist_name="FDA",
            domain_category=indication_class,
            adjusted_prob=adjusted,
            multiplier=mult,
            confidence=confidence,
            signals=signals,
            override_claude=(confidence == "high"),
            blend_weight=0.80,
            raw_data={
                "indication_class": indication_class,
                "base_rate": base_rate,
                "adcom": adcom_status,
                "days_to_pdufa": days_to_pdufa,
                "has_ct_data": ct is not None,
                "phase": phase_key,
            },
        )

    def _get_bias(self, indication_class: str) -> float:
        try:
            conn = sqlite3.connect(str(DB_PATH))
            row = conn.execute(
                "SELECT bias_correction, n FROM fda_bias WHERE indication_class=?",
                (indication_class,)
            ).fetchone()
            conn.close()
            if row and row[1] >= 3:
                return max(0.4, min(2.0, row[0]))
        except Exception:
            pass
        return 1.0

    def record_outcome(self, ticker: str, outcome: int,
                       our_estimate: float, market_implied: float):
        try:
            conn = sqlite3.connect(str(DB_PATH))
            conn.execute("""
                INSERT OR REPLACE INTO fda_outcomes
                (ticker, our_estimate, market_implied, actual_outcome,
                 outcome_label, recorded_at)
                VALUES (?,?,?,?,?,?)
            """, (ticker, our_estimate, market_implied, outcome,
                  "approved" if outcome == 1 else "crl",
                  datetime.now(timezone.utc).isoformat()))
            rows = conn.execute(
                "SELECT our_estimate, actual_outcome FROM fda_outcomes WHERE our_estimate IS NOT NULL"
            ).fetchall()
            if len(rows) >= 3:
                n = len(rows)
                act = sum(r[1] for r in rows) / n
                est = sum(r[0] for r in rows) / n
                corr = max(0.4, min(2.0, act / est if est > 0 else 1.0))
                conn.execute("""
                    INSERT OR REPLACE INTO fda_bias
                    (indication_class, n, approvals, actual_rate, our_mean, mean_error,
                     bias_correction, last_updated)
                    VALUES (?,?,?,?,?,?,?,?)
                """, ("all", n, int(act*n), act, est, est-act, corr,
                      datetime.now(timezone.utc).isoformat()))
            conn.commit()
            conn.close()
        except Exception as e:
            logger.debug(f"FDA outcome record error: {e}")

    def get_status(self) -> dict:
        base = super().get_status()
        base["pdufa_entries"] = len(self._pdufa_cache)
        base["ct_cache_size"] = len(self.ct_lookup._cache)
        return base
