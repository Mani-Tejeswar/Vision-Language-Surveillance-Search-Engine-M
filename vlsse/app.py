import streamlit as st
import os
import sys
from PIL import Image
import numpy as np
import json
from datetime import datetime

# Adjust path to access config
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import config
from modules.search import SearchEngine
from modules.vlm import VLMReasoning
from modules.governance import GovernanceEngine
from modules.multi_camera import MultiCameraManager
from modules.pipeline import Pipeline

st.set_page_config(page_title="VLSSE 3.0 Ethical Sentinel", layout="wide")

# Custom CSS for VLSSE 3.0 Look
st.markdown("""
    <style>
    .main { background-color: #05070a; color: #e0e0e0; }
    .stSidebar { background-color: #0c0f14; }
    .stButton>button { width: 100%; border-radius: 4px; height: 3em; background-color: #1c2128; color: #4ade80; border: 1px solid #2d333b; font-weight: bold; }
    .stButton>button:hover { background-color: #2d333b; border: 1px solid #4ade80; color: #4ade80; }
    .evidence-block { background: #0d1117; padding: 15px; border-radius: 8px; border: 1px solid #30363d; margin-top: 10px; }
    .audit-entry { background: #161b22; padding: 10px; border-radius: 6px; margin-bottom: 8px; font-family: monospace; border-left: 3px solid #58a6ff; }
    .tag { background-color: #23863622; color: #4ade80; padding: 2px 10px; border-radius: 20px; font-size: 0.85em; border: 1px solid #238636; margin-right: 5px; }
    .stExpander { border: 1px solid #30363d; border-radius: 8px; }
    </style>
    """, unsafe_allow_html=True)

st.title("🛡️ VLSSE 3.0: Ethical Sentinel")
st.markdown("##### The Trust Infrastructure for Intelligent Surveillance")

# Sidebar
st.sidebar.header("⚖️ Governance Control")
mode = st.sidebar.radio("Console", ["Sentinel Search", "Identity Analytics", "Chain of Custody", "Ingest Feed"])

# Governance Metrics
governance = GovernanceEngine()
st.sidebar.markdown("---")
st.sidebar.subheader("Search Filters")
f_camera = st.sidebar.selectbox("Camera ID", ["Any", "CAM_01", "CAM_02", "CAM_03", "CAM_04"])
f_conf = st.sidebar.slider("Min Confidence", 0.0, 1.0, 0.5)

st.sidebar.markdown("---")
st.sidebar.subheader("🔔 Alert Configuration")
a_enabled = st.sidebar.checkbox("Enable Email Alerts", value=config.ENABLE_ALERTS)
if a_enabled:
    a_email = st.sidebar.text_input("Recipient Email", value=config.ALERT_RECIPIENT)
    a_user = st.sidebar.text_input("SMTP User (Gmail)", value=config.SMTP_USER)
    a_pass = st.sidebar.text_input("SMTP App Password", value=config.SMTP_PASSWORD, type="password")
    
    # Update config dynamicallly for this session
    config.ENABLE_ALERTS = a_enabled
    config.ALERT_RECIPIENT = a_email
    config.SMTP_USER = a_user
    config.SMTP_PASSWORD = a_pass

st.sidebar.subheader("System Policy")
if st.sidebar.button("Enforce Policy Purge"):
    with st.spinner("Purging data outside retention window..."):
        engine = SearchEngine()
        new_meta = governance.enforce_retention_policy(engine.index.metadata)
        engine.index.metadata = new_meta
        engine.index.save()
    st.sidebar.success("Retention Policy Enforced.")

if mode == "Identity Analytics":
    st.header("� Identity Hub Analytics")
    engine = SearchEngine()
    metadata = engine.index.metadata
    
    if metadata:
        total_identities = len(set(m.get('global_id') for m in metadata))
        total_crops = len(metadata)
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Global Identities", total_identities)
        col2.metric("Total Evidence Crops", total_crops)
        col3.metric("Retention Policy", f"{config.GOVERNANCE_RETENTION_HOURS}h")
        
        # Distribution by Video
        st.subheader("Footage Distribution")
        video_counts = {}
        for m in metadata:
            v = m.get('video_name', 'Unknown')
            video_counts[v] = video_counts.get(v, 0) + 1
        st.bar_chart(video_counts)
        
        # Behavior Tag Cloud (Mock)
        st.subheader("Common Behavior Tags")
        all_tags = []
        for m in metadata:
            all_tags.extend(m.get('behavior_tags', []))
        if all_tags:
            tag_counts = {}
            for t in all_tags:
                tag_counts[t] = tag_counts.get(t, 0) + 1
            st.write(", ".join([f"{k} ({v})" for k, v in sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)]))

        st.markdown("---")
        st.subheader("🛠️ Management Tools")
        col_m1, col_m2 = st.columns(2)
        
        with col_m1:
            st.markdown("### Merge Identities")
            source_id = st.number_input("Source Global ID", min_value=1, step=1)
            target_id = st.number_input("Target Global ID", min_value=1, step=1)
            if st.button("Confirm Merge"):
                if source_id == target_id:
                    st.error("Source and Target cannot be the same.")
                else:
                    from modules.reid import GlobalReID
                    reid = GlobalReID()
                    engine = SearchEngine()
                    new_meta = reid.merge_identities(source_id, target_id, engine.index.metadata)
                    engine.index.metadata = new_meta
                    engine.index.save()
                    st.success(f"Merged #{source_id} into #{target_id}. Index updated.")
                    st.rerun()

        with col_m2:
            st.markdown("### System Health")
            if st.button("Run Diagnostic Check"):
                missing_crops = 0
                for m in metadata:
                    if not os.path.exists(m.get('crop_path', '')):
                        missing_crops += 1
                
                if missing_crops == 0:
                    st.success("Indexing Integrity: 100% (All evidence paths verified)")
                else:
                    st.warning(f"Indexing Integrity: {((total_crops-missing_crops)/total_crops)*100:.1f}% ({missing_crops} missing crops)")
                st.info(f"FAISS Index Size: {total_crops} vectors")
    else:
        st.info("No data available for analytics.")

elif mode == "Ingest Feed":
    st.header("📥 Secure Data Ingestion")
    
    st.info("💡 You can now upload and process multiple feeds simultaneously.")
    uploaded_files = st.file_uploader("Upload Footage", type=["mp4", "avi", "mov"], accept_multiple_files=True)
    
    if uploaded_files:
        feed_data = []
        for i, up_file in enumerate(uploaded_files):
            temp_path = os.path.join(config.VIDEO_DIR, up_file.name)
            with open(temp_path, "wb") as f:
                f.write(up_file.getbuffer())
            
            cam_id = f"CAM_{str(i+1).zfill(2)}"
            feed_data.append({"path": temp_path, "camera_id": cam_id, "name": up_file.name})
            st.write(f"✅ Queued: {up_file.name} as `{cam_id}`")

        if st.button("🚀 Authorize & Initialise Multi-Feed Processing"):
            governance.log_event("USER_AUTHORIZED_MULTI_INGEST", {"user": "Analyst_Alpha", "files": [f['name'] for f in feed_data]})
            
            with st.spinner("Processing feeds in parallel..."):
                try:
                    manager = MultiCameraManager()
                    manager.process_feeds(feed_data)
                    st.success(f"Successfully processed {len(feed_data)} feeds. Audit trail updated.")
                except Exception as e:
                    st.error(f"Multi-Feed Error: {e}")

elif mode == "Chain of Custody":
    st.header("📜 Chain of Custody Audit Log")
    
    if st.button("📄 Export Formal Audit Report"):
        report_path = os.path.join(config.DATA_DIR, f"audit_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
        if governance.export_audit_log(report_path):
            st.success(f"Report exported to: {report_path}")
        else:
            st.error("Failed to export report.")

    if os.path.exists(config.AUDIT_LOG_FILE):
        with open(config.AUDIT_LOG_FILE, 'r') as f:
            logs = json.load(f)
        
        for entry in reversed(logs):
            st.markdown(f"""
                <div class="audit-entry">
                [{entry['timestamp']}] <b>{entry['event_type']}</b><br/>
                Details: {entry['details']}
                </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No audit logs found.")

elif mode == "Sentinel Search":
    st.header("🔍 Verified Evidence Search")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input("Enter description or behavior...", placeholder="e.g. 'person looking into parked cars'")
        image_query = st.file_uploader("OR Search by Image", type=["jpg", "png", "jpeg"])
    with col2:
        k = st.number_input("Max Identities", 5, 50, 10)
    
    if st.button("Query Sentinel") or query or image_query:
        engine = SearchEngine()
        results = []
        
        filters = {
            "min_confidence": f_conf,
            "camera_id": f_camera if f_camera != "Any" else None
        }

        if image_query:
            # Search by Image
            governance.log_event("IMAGE_SEARCH_PERFORMED", {"filename": image_query.name, "user": "Analyst_Alpha"})
            img = Image.open(image_query)
            # Convert to numpy for SearchEngine
            img_np = np.array(img)
            results = engine.search_by_image(img_np, k=k*5)
            # Filtering for image search results
            if filters.get('camera_id') or filters.get('min_confidence'):
                filtered = []
                for meta, score in results:
                    if filters.get('camera_id') and meta.get('camera_id') != filters['camera_id']: continue
                    if filters.get('min_confidence') and meta.get('confidence', 0) < filters['min_confidence']: continue
                    filtered.append((meta, score))
                results = filtered
        elif query:
            # Search by Text
            governance.log_event("SEARCH_PERFORMED", {"query": query, "filters": filters, "user": "Analyst_Alpha"})
            results = engine.search(query, k=k*5, filters=filters)
            
        if results:
            # Group by GLOBAL ID
            global_groups = {}
            for meta, score in results:
                gid = meta.get('global_id', 'Unknown')
                if gid not in global_groups:
                    global_groups[gid] = {'best_meta': meta, 'best_score': score, 'appearances': []}
                global_groups[gid]['appearances'].append(meta)

            sorted_groups = sorted(global_groups.items(), key=lambda x: x[1]['best_score'], reverse=True)
            
            if not sorted_groups:
                st.warning("No matches found for this query or filters.")
            
            for gid, data in sorted_groups[:k]:
                with st.expander(f"👤 Identity Hub #{gid} (Saliency: {data['best_score']:.2f})"):
                    # Rest of the UI remains mostly similar...
                    m_col1, m_col2 = st.columns([1, 2])
                    # ... (abbreviated for compactness, only showing key improvements)
                    with m_col1:
                        img_path = data['best_meta'].get("crop_path")
                        if os.path.exists(img_path):
                            st.image(img_path, use_container_width=True)
                        else:
                            st.warning("Original Evidence Purged")
                            
                        tags = data['best_meta'].get('behavior_tags', [])
                        if tags:
                            tag_html = "".join([f'<span class="tag">{t}</span>' for t in tags])
                            st.markdown(tag_html, unsafe_allow_html=True)

                    with m_col2:
                         st.markdown("#### 🔗 Chain of Verifiable Evidence")
                         tabs = st.tabs(["Timeline", "Reasoning", "Technical"])
                         with tabs[0]:
                             # Display chronological timeline
                             from modules.behavior import BehaviorAnalyzer
                             for entry in sorted(data['appearances'], key=lambda x: x.get('timestamp', 0)):
                                 col_t1, col_t2 = st.columns([3, 1])
                                 with col_t1:
                                     st.markdown(f"**{entry['video_name']}** at {entry['timestamp']:.2f}s (Conf: {entry['confidence']:.2f})")
                                 with col_t2:
                                     tags = entry.get('behavior_tags', [])
                                     flags = BehaviorAnalyzer.flag_specific_behaviors(tags)
                                     for f in flags:
                                         if f == "PHONE":
                                             st.error("📱 PHONE USE")
                                         elif f == "TALKING":
                                             st.warning("🗣️ TALKING")
                         with tabs[1]:
                              if st.button("Generate Narrative", key=f"vlm_{gid}"):
                                  vlm = VLMReasoning()
                                  all_paths = [m.get('crop_path') for m in data['appearances'] if os.path.exists(m.get('crop_path', ''))]
                                  st.info(vlm.generate_storyline(all_paths[:3]))
                         with tabs[2]:
                              st.json(governance.generate_confidence_evidence(data['best_meta']))
