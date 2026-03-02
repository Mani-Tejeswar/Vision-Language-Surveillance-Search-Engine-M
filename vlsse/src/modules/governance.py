import os
from typing import List, Dict, Any
import json
import logging
from datetime import datetime, timedelta
import sys

# Adjust path to access config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class GovernanceEngine:
    """
    Manages data retention policies and audit logging (Chain of Custody).
    Ensures that VLSSE 3.0 remains an 'Ethical Sentinel'.
    """
    def __init__(self, audit_log_path: str = config.AUDIT_LOG_FILE):
        self.logger = logging.getLogger(__name__)
        self.audit_log_path = audit_log_path
        self._ensure_audit_log()

    def _ensure_audit_log(self):
        if not os.path.exists(self.audit_log_path):
            with open(self.audit_log_path, 'w') as f:
                json.dump([], f)

    def log_event(self, event_type: str, details: dict):
        """Record an event for the digital chain of custody."""
        event = {
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            "details": details
        }
        try:
            with open(self.audit_log_path, 'r+') as f:
                data = json.load(f)
                data.append(event)
                f.seek(0)
                json.dump(data, f, indent=4)
        except Exception as e:
            self.logger.error(f"Failed to write to audit log: {e}")

    def export_audit_log(self, output_path: str):
        """Export the audit log to a human-readable CSV or text format."""
        try:
            if not os.path.exists(self.audit_log_path):
                return False
            with open(self.audit_log_path, 'r') as f:
                logs = json.load(f)
            
            with open(output_path, 'w') as f:
                f.write("Chain of Custody Report\n")
                f.write("========================\n\n")
                for entry in logs:
                    f.write(f"[{entry['timestamp']}] {entry['event_type']}\n")
                    f.write(f"Details: {entry['details']}\n")
                    f.write("-" * 20 + "\n")
            return True
        except Exception as e:
            self.logger.error(f"Failed to export audit log: {e}")
            return False

    def enforce_retention_policy(self, index_metadata: List[Dict]):
        """
        Identify and flag records for deletion based on the retention policy.
        In 3.0, we don't just delete; we 'archive' or 'purge' sensitive data.
        """
        now = datetime.now()
        retention_limit = now - timedelta(hours=config.GOVERNANCE_RETENTION_HOURS)
        
        purged_count = 0
        active_metadata = []
        
        for meta in index_metadata:
            # Assuming 'timestamp' in metadata is relative to video start, 
            # we'd need an absolute ingest_time for proper retention.
            # For this MVP, we'll assume ingest_time is stored in meta.
            ingest_time_str = meta.get('ingest_time')
            if not ingest_time_str:
                active_metadata.append(meta)
                continue
                
            ingest_time = datetime.fromisoformat(ingest_time_str)
            if ingest_time < retention_limit:
                # Purge sensitive crop
                crop_path = meta.get('crop_path')
                if crop_path and os.path.exists(crop_path):
                    try:
                        os.remove(crop_path)
                        purged_count += 1
                    except Exception as e:
                        self.logger.error(f"Failed to purge crop {crop_path}: {e}")
                # We don't add to active_metadata if we want it fully purged from index
                continue
            
            active_metadata.append(meta)
            
        if purged_count > 0:
            self.log_event("DATA_PURGE", {"count": purged_count, "policy": f"{config.GOVERNANCE_RETENTION_HOURS}h"})
            
        return active_metadata

    def generate_confidence_evidence(self, meta: dict) -> dict:
        """
        Returns the specific evidence chain for an AI conclusion.
        """
        return {
            "track_id": meta.get('track_id'),
            "global_id": meta.get('global_id'),
            "behavior_tags": meta.get('behavior_tags', []),
            "source_video": meta.get('video_name'),
            "timestamp": meta.get('timestamp'),
            "confidence": meta.get('confidence'),
            "verifiability_score": 0.95 # Simulated metric
        }
