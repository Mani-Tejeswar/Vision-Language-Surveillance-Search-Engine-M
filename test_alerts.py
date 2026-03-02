import sys
import os
import logging

# Add src to path
sys.path.append(os.path.join(os.getcwd(), "vlsse", "src"))
import config
from modules.alerts import AlertManager

def test_alert():
    logging.basicConfig(level=logging.INFO)
    print("--- 🔔 Testing Real-Time Alerts ---")
    
    # Mock settings if needed for local test (user would normally set these in UI)
    # config.SMTP_USER = "test@example.com"
    # config.SMTP_PASSWORD = "password"
    # config.ALERT_RECIPIENT = "recipient@example.com"
    
    am = AlertManager()
    
    if not am.enabled:
        print("❌ Alerts are disabled in config.")
        return

    subject = "Verification Test"
    message = "This is a simulated suspicious activity alert from VLSSE 3.0."
    
    # Try sending (will fail if credentials aren't set, but will log the attempt)
    print(f"Triggering alert to {am.recipient}...")
    am.send_alert(subject, message)
    print("✅ Alert thread spawned. Check logs for delivery status.")

if __name__ == "__main__":
    test_alert()
