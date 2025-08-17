from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import smtplib
from email.mime.text import MIMEText
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

app = FastAPI(title="AI Meeting Notes Summarizer API")

origins = [
    "http://localhost:3001",
    "http://127.0.0.1:3001",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SummaryRequest(BaseModel):
    transcript: str
    prompt: str

class ShareRequest(BaseModel):
    summary: str
    recipients: list[str]



try:
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
except KeyError:
    raise RuntimeError("GEMINI_API_KEY not found in environment variables.")

@app.post("/api/summarize")
async def summarize_notes(request: SummaryRequest):

    try:
        model = genai.GenerativeModel("gemini-2.5-flash-preview-05-20")

        # Structured prompt for clarity with numbered lists
        full_prompt = f"""
You are an AI assistant specialized in generating professional meeting notes.

Input Transcript:
{request.transcript}

Instructions:
1. Key Takeaways:
   Summarize the main points in a clear, concise manner
   Use numbered lists for easy reference
   Keep each point brief but informative

2. Action Items:
   List all action items with clear owners
   Format as: "[Owner]: [Action Item]"
   Include deadlines if mentioned
   Number each action item

3. Decisions Made (if any):
   List key decisions with supporting context
   Note who made each decision

4. Follow-up Items (if any):
   List items that need follow-up
   Include responsible parties

Additional instructions from user:
{request.prompt}

Please ensure the output is well-structured with clear section headers and proper numbering. Use professional language throughout.
"""

        # Generate summary
        response = model.generate_content(full_prompt)
        text = response.text

        # Return the AI's response directly as a formatted string
        return {"summary": text.strip()}



    except Exception as e:
        print(f"[ERROR] Summarization failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate summary.")

def validate_email(email: str) -> bool:
    import re
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))

@app.post("/api/share")
async def share_summary(request: ShareRequest):

    # Input validation
    if not request.summary or not request.summary.strip():
        raise HTTPException(status_code=400, detail="Summary cannot be empty")
        
    if not request.recipients:
        raise HTTPException(status_code=400, detail="At least one recipient is required")
    
    # Validate email format for all recipients
    invalid_emails = [email for email in request.recipients if not validate_email(email)]
    if invalid_emails:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid email format for: {', '.join(invalid_emails)}"
        )
    
    try:
        # Environment variable validation
        required_vars = ["EMAIL_USER", "EMAIL_PASS"]
        missing_vars = [var for var in required_vars if not os.environ.get(var)]
        if missing_vars:
            raise HTTPException(
                status_code=500,
                detail=f"Missing required environment variables: {', '.join(missing_vars)}"
            )
            
        sender_email = os.environ["EMAIL_USER"]
        sender_password = os.environ["EMAIL_PASS"]
        smtp_server = "smtp.gmail.com"
        smtp_port = 587
        
        current_date = datetime.now().strftime("%B %d, %Y")
        formatted_summary = request.summary.replace('\n', '<br>')
        message_body = f'''
<!DOCTYPE html>
<html>
<head>
    <style>
        body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; max-width: 800px; margin: 0 auto; }}
        .header {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
        .section {{ margin: 20px 0; }}
        .section-title {{ color: #2c3e50; font-size: 18px; font-weight: bold; margin: 15px 0 10px; }}
        .action-item, .decision, .follow-up {{ margin: 10px 0; padding-left: 15px; border-left: 3px solid #3498db; }}
        .footer {{ margin-top: 30px; padding-top: 10px; border-top: 1px solid #eee; color: #7f8c8d; font-size: 0.9em; }}
    </style>
</head>
<body>
    <div class="header">
        <h2 style="font-weight: bold; color: #1a365d;">MEETING SUMMARY</h2>
        <p><strong>Date:</strong> {current_date}</p>
    </div>

    <div class="email-body">
        <p>Dear Team,</p>
        
        <p>Please find below the summary of our recent meeting. Should you have any questions or require further clarification, feel free to reach out.</p>
        
        <div class="content">
            {formatted_summary}
        </div>
        
        <div class="footer">
            <p>Best regards,<br><strong>AI Meeting Assistant</strong></p>
            <p style="font-size: 0.8em; color: #95a5a6;">This is an automated message. Please do not reply directly to this email.</p>
        </div>
    </div>
</body>
</html>
'''
        message = MIMEText(message_body, 'html')
        message["Subject"] = "AI-Generated Meeting Summary"
        message["From"] = sender_email
        message["To"] = ", ".join(request.recipients)
        
        # Send email with retry mechanism
        max_retries = 3
        for attempt in range(max_retries):
            try:
                with smtplib.SMTP(smtp_server, smtp_port, timeout=10) as server:
                    server.ehlo()
                    server.starttls()
                    server.ehlo()
                    server.login(sender_email, sender_password)
                    server.sendmail(
                        sender_email, 
                        request.recipients, 
                        message.as_string()
                    )
                # If we get here, email was sent successfully
                return {
                    "status": "success",
                    "message": "Summary shared successfully!",
                    "recipients": request.recipients,
                    "timestamp": datetime.utcnow().isoformat()
                }
                
            except smtplib.SMTPAuthenticationError as e:
                error_msg = "Authentication failed. Please check your email credentials."
                if "Application-specific password required" in str(e):
                    error_msg += " You may need to use an App Password if you have 2FA enabled."
                raise HTTPException(status_code=401, detail=error_msg)
                
            except smtplib.SMTPRecipientsRefused as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Recipient email(s) rejected by server: {', '.join(e.recipients.keys())}"
                )
                
            except (smtplib.SMTPException, ConnectionError, TimeoutError) as e:
                if attempt == max_retries - 1:  # Last attempt failed
                    raise HTTPException(
                        status_code=503,
                        detail=f"Failed to send email after {max_retries} attempts: {str(e)}"
                    )
                # Wait before retrying (exponential backoff)
                time.sleep(2 ** attempt)
                
            except Exception as e:
                # Catch any other unexpected errors
                raise HTTPException(
                    status_code=500,
                    detail=f"An unexpected error occurred: {str(e)}"
                )
                
    except HTTPException:
        # Re-raise HTTP exceptions as they're already properly formatted
        raise
        
    except Exception as e:
        # Catch any other unexpected errors
        raise HTTPException(
            status_code=500,
            detail=f"An unexpected error occurred: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",  # module:app
        host="127.0.0.1",
        port=8001,
        reload=True,  # auto-reload on code changes
    )

