# Put the app online (Streamlit Community Cloud, free)

Community Cloud runs the app straight from the GitHub repository. A push updates the page, but the
agent behind it is started once and kept in memory. After a push that changes anything in `src/`,
restart the app: **Manage app** > the three-dot menu > **Reboot app**.

1. Sign in at https://share.streamlit.io with the GitHub account that owns the repository.
2. Choose **Create app**, then say you already have one, and fill in:
   - Repository: `BhanuPanuganti/Text-to-SQL-analyst`
   - Branch: `master`
   - Main file path: `app/streamlit_app.py`
3. Open **Advanced settings**. Pick Python **3.12** and paste this into **Secrets**, with your own key:

   ```toml
   GROQ_API_KEY = "your key"
   ```

4. Save and deploy. Installing takes a few minutes; the first visit then takes about a minute more
   while the server downloads the data and builds the database.

Good to know:

- **Keep keys in Secrets only**, never in a file in the repository.
- **Leave the Langfuse keys out** unless you want strangers' questions recorded in your account.
- The app sleeps after 12 hours without visitors. The next visitor wakes it, which can mean building
  the database again.
- Visitors share your Groq limit. When it's used up, questions fail until it resets.
- If the app says it couldn't start, open **Manage app** to see the logs. The usual cause is a
  missing or mistyped key.
