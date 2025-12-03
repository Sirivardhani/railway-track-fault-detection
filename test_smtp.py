# test_smtp.py — quick SMTP tester (uses env vars)
import os
import smtplib
from email.mime.text import MIMEText

sender = os.environ.get("SENDER_EMAIL")
pw = os.environ.get("EMAIL_APP_PASSWORD")
receiver = sender  # send to self for quick test
if not sender or not pw:
    print("SENDER_EMAIL or EMAIL_APP_PASSWORD not set in env.")
    raise SystemExit(1)

msg = MIMEText("This is a test from test_smtp.py")
msg["Subject"] = "SMTP test"
msg["From"] = sender
msg["To"] = receiver

try:
    with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as s:
        s.ehlo()
        s.starttls()
        s.ehlo()
        s.login(sender, pw)
        s.sendmail(sender, [receiver], msg.as_string())
    print("Test email sent OK to", receiver)
except Exception as e:
    print("SMTP test failed:", repr(e))
