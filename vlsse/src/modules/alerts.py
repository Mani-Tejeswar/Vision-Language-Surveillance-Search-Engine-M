import smtplib
import logging
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
import threading
import sys

# Adjust path to access config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class AlertManager:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.enabled = config.ENABLE_ALERTS
        self.server = config.SMTP_SERVER
        self.port = config.SMTP_PORT
        self.user = config.SMTP_USER
        self.password = config.SMTP_PASSWORD
        self.recipient = config.ALERT_RECIPIENT

    def send_alert(self, subject: str, message: str, image_path: str = None):
        """Send an email alert asynchronously."""
        if not self.enabled:
            return

        if not self.user or not self.password or not self.recipient:
            self.logger.warning("SMTP credentials or recipient not configured. Skipping alert.")
            return

        # Run in a separate thread to avoid blocking the vision pipeline
        thread = threading.Thread(target=self._send_email_sync, args=(subject, message, image_path))
        thread.daemon = True
        thread.start()

    def _send_email_sync(self, subject: str, message: str, image_path: str = None):
        try:
            msg = MIMEMultipart()
            msg['From'] = self.user
            msg['To'] = self.recipient
            msg['Subject'] = f"🛡️ VLSSE ALERT: {subject}"

            msg.attach(MIMEText(message, 'plain'))

            if image_path and os.path.exists(image_path):
                with open(image_path, 'rb') as f:
                    img_data = f.read()
                    image = MIMEImage(img_data, name=os.path.basename(image_path))
                    msg.attach(image)

            with smtplib.SMTP(self.server, self.port) as server:
                server.starttls()
                server.login(self.user, self.password)
                server.send_message(msg)
            
            self.logger.info(f"Alert sent to {self.recipient}: {subject}")
        except Exception as e:
            self.logger.error(f"Failed to send alert: {e}")

if __name__ == "__main__":
    # Quick test
    logging.basicConfig(level=logging.INFO)
    am = AlertManager()
    print("AlertManager initialized. Use send_alert() to test.")
