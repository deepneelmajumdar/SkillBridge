# SkillBridge: The Career Roadmap Builder

A beginner-friendly Streamlit app that runs two distinct IBM Granite-powered
agents: a skill-gap analyst followed by a career roadmap coach. The coach receives
the analyst's report directly, so the final advisory is based on the identified
gaps.

## Run locally

1. Install Python 3.10 or later.
2. Create and activate a virtual environment.
3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Put a valid IBM watsonx API key in `WATSONX_API_KEY` in the local `.env` file.
   The project ID, endpoint, Granite model ID, and space ID are already configured
   in that file. Keep `.env` private; it is excluded by `.gitignore`.
5. Start the app:

   ```powershell
   streamlit run app.py
   ```

The UI never asks for credentials. If background details or a target role are
unclear, the analyst asks two short questions before the coaching agent runs.
Completed advisories can be downloaded as a text file.

## Credential safety

The API key supplied with the project request was exposed in the conversation.
For safety, it was not copied into this workspace. Revoke or rotate that key in
IBM Cloud and set the replacement in the local `.env` file before running the
app. Do not commit or share `.env`.
