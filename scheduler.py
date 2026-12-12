import logging
import os
import smtplib
import uuid
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

load_dotenv()

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
CREDENTIALS_FILE = "credentials.json"
TOKEN_FILE = "token.json"
IST = ZoneInfo("Asia/Kolkata")


def get_calendar_service():
    """Authenticate and return the Google Calendar API service using OAuth2 credentials."""
    creds = None
    if Path(TOKEN_FILE).exists():
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not Path(CREDENTIALS_FILE).exists():
                raise FileNotFoundError(
                    "credentials.json not found. Download OAuth Desktop credentials from Google Cloud Console."
                )
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        Path(TOKEN_FILE).write_text(creds.to_json(), encoding="utf-8")

    return build("calendar", "v3", credentials=creds)


def get_next_interview_slot() -> tuple[datetime, datetime]:
    """Calculate the next available business day interview slot at 11:00 AM IST (30 minutes)."""
    now_ist = datetime.now(IST)
    target_day = now_ist + timedelta(days=1)
    while target_day.weekday() >= 5:
        target_day += timedelta(days=1)

    start_dt = target_day.replace(hour=11, minute=0, second=0, microsecond=0)
    end_dt = start_dt + timedelta(minutes=30)
    return start_dt, end_dt


def create_google_meet_invite(
    candidate_name: str,
    candidate_email: str,
    job_title: str,
) -> dict[str, str]:
    """Create a Google Calendar event with an auto-generated Google Meet link and attendee invite."""
    service = get_calendar_service()
    start_dt, end_dt = get_next_interview_slot()

    event_body = {
        "summary": f"RBG.AI Technical Interview — {job_title} ({candidate_name})",
        "description": (
            f"Dear {candidate_name},\n\n"
            f"Congratulations! Your application for the {job_title} position at RBG.AI "
            f"has passed our initial screening.\n\n"
            f"Please join the Google Meet session using the link attached to this invitation "
            f"at the scheduled time."
        ),
        "start": {
            "dateTime": start_dt.isoformat(),
            "timeZone": "Asia/Kolkata",
        },
        "end": {
            "dateTime": end_dt.isoformat(),
            "timeZone": "Asia/Kolkata",
        },
        "attendees": [
            {"email": candidate_email, "displayName": candidate_name},
        ],
        "conferenceData": {
            "createRequest": {
                "requestId": uuid.uuid4().hex,
                "conferenceSolutionKey": {"type": "hangoutsMeet"},
            }
        },
        "reminders": {
            "useDefault": False,
            "overrides": [
                {"method": "email", "minutes": 60},
                {"method": "popup", "minutes": 15},
            ],
        },
    }

    created_event = (
        service.events()
        .insert(
            calendarId="primary",
            body=event_body,
            conferenceDataVersion=1,
            sendUpdates="all",
        )
        .execute()
    )

    meet_link = created_event.get("hangoutLink", "")
    formatted_time = start_dt.strftime("%A, %d %b %Y at %I:%M %p IST")

    logger.info("Scheduled Google Meet interview for %s (%s) at %s", candidate_name, job_title, formatted_time)

    return {
        "meet_link": meet_link,
        "scheduled_time": formatted_time,
        "event_link": created_event.get("htmlLink", ""),
    }


def send_confirmation_email(
    candidate_name: str,
    candidate_email: str,
    job_title: str,
    meet_link: str,
    scheduled_time: str,
) -> bool:
    """Send a formal HTML interview confirmation email with the Google Meet link via Gmail SMTP."""
    sender_email = os.getenv("SENDER_EMAIL")
    app_password = os.getenv("GMAIL_APP_PASSWORD")

    if not sender_email or not app_password:
        raise EnvironmentError("SENDER_EMAIL or GMAIL_APP_PASSWORD is missing in the .env file.")

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"Interview Scheduled: {job_title} at RBG.AI"
    msg["From"] = f"RBG.AI Talent Acquisition <{sender_email}>"
    msg["To"] = candidate_email

    html_content = (
        '<html><body style="font-family: Arial, sans-serif; color: #1f2937; line-height: 1.6;">'
        '<div style="max-width: 600px; margin: auto; padding: 24px; border: 1px solid #e5e7eb; border-radius: 10px;">'
        f'<h2 style="color: #111827;">Congratulations, {candidate_name}!</h2>'
        f'<p>Thank you for applying for the <strong>{job_title}</strong> position at <strong>RBG.AI</strong>. '
        'We are pleased to inform you that you have passed our initial screening, and your technical interview '
        'has been scheduled.</p>'
        '<div style="background-color: #f3f4f6; padding: 16px; border-radius: 8px; margin: 18px 0;">'
        f'<p style="margin: 4px 0;"><strong>Position:</strong> {job_title}</p>'
        f'<p style="margin: 4px 0;"><strong>Scheduled Time:</strong> {scheduled_time}</p>'
        '</div>'
        '<p style="text-align: center; margin: 24px 0;">'
        f'<a href="{meet_link}" style="background-color: #2563eb; color: #ffffff; padding: 12px 24px; text-decoration: none; border-radius: 6px; font-weight: bold;">'
        'Join Google Meet Interview</a></p>'
        f'<p style="font-size: 13px; color: #6b7280;">Direct Meeting Link: <a href="{meet_link}">{meet_link}</a><br/>'
        'An official Google Calendar invitation has also been sent to your email address.</p>'
        '<p>Best regards,<br/><strong>RBG.AI Talent Acquisition Team</strong></p>'
        '</div></body></html>'
    )

    msg.attach(MIMEText(html_content, "html"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender_email, app_password)
        server.sendmail(sender_email, candidate_email, msg.as_string())

    return True


def send_rejection_feedback_email(
    candidate_name: str,
    candidate_email: str,
    job_title: str,
) -> bool:
    """Send a polite application status update email when the candidate is not shortlisted."""
    sender_email = os.getenv("SENDER_EMAIL")
    app_password = os.getenv("GMAIL_APP_PASSWORD")

    if not sender_email or not app_password:
        raise EnvironmentError("SENDER_EMAIL or GMAIL_APP_PASSWORD is missing in the .env file.")

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"Application Update: {job_title} at RBG.AI"
    msg["From"] = f"RBG.AI Talent Acquisition <{sender_email}>"
    msg["To"] = candidate_email

    html_content = (
        '<html><body style="font-family: Arial, sans-serif; color: #1f2937; line-height: 1.6;">'
        '<div style="max-width: 600px; margin: auto; padding: 24px; border: 1px solid #e5e7eb; border-radius: 10px;">'
        f'<h2 style="color: #111827;">Thank You for Applying, {candidate_name}</h2>'
        f'<p>We appreciate your interest in the <strong>{job_title}</strong> position at <strong>RBG.AI</strong> '
        'and the time you took to share your resume with us.</p>'
        '<p>After careful review during our initial screening process, we regret to inform you that your '
        'application was not selected to move forward to the interview stage for this role.</p>'
        '<p>We encourage you to explore future opportunities with us as new positions open. '
        'We wish you every success in your career endeavors.</p>'
        '<p>Warm regards,<br/><strong>RBG.AI Talent Acquisition Team</strong></p>'
        '</div></body></html>'
    )

    msg.attach(MIMEText(html_content, "html"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender_email, app_password)
        server.sendmail(sender_email, candidate_email, msg.as_string())

    return True


def schedule_and_notify_candidate(
    candidate_name: str,
    candidate_email: str,
    job_title: str,
) -> dict[str, str]:
    """Create a Google Meet calendar invitation and send a confirmation email to the shortlisted candidate."""
    meet_details = create_google_meet_invite(
        candidate_name=candidate_name,
        candidate_email=candidate_email,
        job_title=job_title,
    )
    send_confirmation_email(
        candidate_name=candidate_name,
        candidate_email=candidate_email,
        job_title=job_title,
        meet_link=meet_details["meet_link"],
        scheduled_time=meet_details["scheduled_time"],
    )
    return meet_details