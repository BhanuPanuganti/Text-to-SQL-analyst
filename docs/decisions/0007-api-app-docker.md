# 0007: API, web app and deployment

Status: accepted (M5)

## Decisions

1. **The app only talks to the API, over HTTP.** The API is the single way in, and another client
   could replace the app. Without `ANALYST_API_URL`, the app starts the API in a background thread,
   because free hosts run one program, not two.
2. **An unanswered question is HTTP 200 with `status: "error"`.** HTTP errors are kept for bad
   requests (422), unknown conversations (404) and replies nobody asked for (409).
3. **Conversations live in memory, at most 200.** The least recently used one is dropped first.
   A restart loses them all, and the API must run as one process. That is enough for a demo; a
   persistent LangGraph checkpointer would replace it.
4. **Text is escaped before display.** Answers can contain text from the data or the model, so
   the app never renders it as Markdown: a planted link or image stays plain text.
5. **Example buttons start a new conversation.** Found by using the app: "Who are our best
   sellers?" clicked after a revenue question was read as a follow-up, took its meaning from that
   question and skipped the clarification. The same question *typed* mid-conversation still
   behaves that way; the app shows how it was understood.
6. **One container runs both processes.** Only the web app's port is public. The web app starts
   once the API is ready, and if either stops, the container stops so the host can restart it.
7. **The embedding model and database are baked into the image; API keys never are.**
   `.dockerignore` excludes everything by default, so `.env` can't be copied by accident.

8. **Hosted on Streamlit Community Cloud, not Hugging Face Spaces** as first planned: creating a
   Docker Space now needs a paid plan. The Docker image still works on any other host.
9. **The server downloads the data itself.** On first start it fetches the CSVs from Kaggle and
   builds the database (about 30 seconds when tested in a 1 GB container), so the dataset is never
   committed.
10. **No example lookup on the free host.** It needs PyTorch. In the benchmark the glossary-only
    setup scored 96/107 and the full system 97/107, so little should be lost; the hosted setup
    itself (everything except examples) was not measured.

## Found by using the live app

Asked "what about 2017?" with no question before it, the app invented a report with inflated
numbers. Three causes, three fixes:

- **No topic.** A short opening message that names no business term, table or column now gets
  "What would you like to know about?" instead of a guess.
- **Repeated rows.** Items, payments and reviews each have several rows per order, so joining two
  of them directly counts orders more than once. A glossary rule now applies whenever a question
  needs two of these tables.
- **No definitions.** When no glossary word matched, the LLM got every table but no definitions, and
  counted freight as revenue. It now gets all of them.

The number check can't catch this kind of error: it compares the text with the query's result, not
the query with the question.

## Known limits

- No login and no limit per visitor. On a free LLM plan, a few busy visitors can use up the
  day's tokens for everyone; the app then says the model is unavailable.
- Broad questions are the weak spot. "How did the business perform in 2017?" makes the LLM pack many
  calculations into one query, and one can be wrong while the rest are right. On the live app it
  reported about 2,600 repeat customers; the CSVs give 1,256. The query joined the customers to their
  orders and then counted rows, so a customer with three orders counted three times. Revenue, orders,
  average order value, freight, delivery time and late rate in the same answer were correct. The
  number check passes such an answer, because the text matches the query's result. The SQL is always
  shown, so it can be checked. Adding a glossary rule per mistake would not scale; asking for one
  thing at a time works better.
