# Incident KB assistant: setup on Windows

Project folder: `C:\Incident knowledge base articles\Rag`

```
Rag\
  rag_pipeline.py        indexing, search, cited answers (replaces your current file)
  app.py                 local server: the combined app + Open WebUI connection
  simulator.py           simulated calls and outage detection, running inside the server
  static\index.html      the combined page (dashboard, agent screen, employee chat)
  requirements.txt
  Documents\             put the KB Word files here (KB00001_....docx)
  Chroma_store\          created by --build
  kb_articles.json       created by --build
```

## 1. Ollama models (one time)

Install Ollama from ollama.com if it isn't already, then in a terminal:

```
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

`llama3.2:3b` is small and runs on most laptops. To use another model, change `CHAT_MODEL` at the top of `rag_pipeline.py`.

## 2. Python environment

```
cd "C:\Incident knowledge base articles\Rag"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Add the KB articles and build the index

Copy the 25 `KB000xx_....docx` files into `Documents\`. The index file
(`KB_Index_and_Known_Gaps.docx`) can sit there too; it is skipped automatically.

```
python rag_pipeline.py --build
```

You should see `Loaded 25 KB articles, split into ... chunks`. Re-run `--build` whenever articles change.
Stop the server first, because Windows locks the `Chroma_store` folder while it is in use.

## 4. Test search and answers from the terminal

Search is **hybrid**: vector similarity (meaning) plus keyword search (exact words and error codes),
merged together, then **reranked** by a small model that reads the question and each article side by side.

After updating the files, install the one new package (the reranker), still inside `.venv`:

```
pip install -r requirements.txt
```

The reranker model (about 35 MB) downloads automatically the first time you search, into
`.rerank_cache\`. It needs internet once. If it can't load, search still works without it and says so.
Add `.rerank_cache/` and `easy_steps_cache.json` to your `.gitignore`.

```
python rag_pipeline.py --query "VPN drops right after I approve the Okta push"
python rag_pipeline.py --query "0xC0000234"
python rag_pipeline.py --query "laptop connects to wifi but lands on the guest VLAN"
```

Each result shows every signal used to rank it:

```
Reranker: on   threshold: 0.3
[1] KB00003 Active Directory - "Account locked ..."
     vector 0.58 | keyword 3.5 | rerank 0.91  exact code match
```

- **vector**: similarity in meaning, 0 to 1.
- **keyword**: how strongly the exact words matched (0 means no shared words; there is no upper limit).
- **rerank**: the reranker's relevance score, 0 to 1. This decides the final order and whether a result is shown.
- **exact code match**: an error code from the question appears in the article. Such articles go first and always count as confident.

Answers come in two styles from the same search:

```
python rag_pipeline.py --ask "VPN drops right after I approve the Okta push"
python rag_pipeline.py --ask "VPN drops right after I approve the Okta push" --audience employee
```

The agent style names the KB article, the likely cause, the steps, when to escalate and what to ask
the user. The employee style uses plain language and only steps an employee can do themselves.

### Tuning the confidence bar

Every result is checked against one bar:

- `MIN_RERANK` (default 0.30) when the reranker is on.
- `MIN_SIMILARITY` (default 0.55) when it's off.

Both are near the top of `rag_pipeline.py`. Results above the bar show as normal suggestions. On the
agent screen, if nothing clears the bar, the closest article still appears as a **Possible match**
(dashed card), so the agent always has something to check.

To tune, run the exact text an agent would type, headline and description together:

```
python rag_pipeline.py --query "VPN keeps dropping. It disconnects a few seconds after I approve the Okta push on my phone"
```

Look at the rerank score of the right article. If real tickets keep landing just under the bar,
lower it a little (for example 0.30 to 0.20). If gap questions (like the guest VLAN one) clear it,
raise it. No rebuild is needed. Restart the server after changing it.

### Measuring instead of guessing

`eval_questions.json` holds 70 labelled test questions: 56 that a KB article covers (headline-style,
plain-language and bare error codes, including the look-alike pairs such as KB00017/KB00018) and 14 it
does not (the four known gaps and some off-topic HR questions). With Ollama running and the index built:

```
python tune_retrieval.py                  # scores current settings and recommends MIN_RERANK
python tune_retrieval.py --sweep          # also compares FETCH_CHUNKS, RERANK_CANDIDATES, RRF_K
python tune_retrieval.py --sweep --chunks # also compares chunk sizes (temporary index; yours is untouched)
```

It writes `tuning_report.md` (a table of every bar, the recommendation, and each question that goes
wrong) and `tuning_results.csv`. Put the recommended value into `rag_pipeline.py`. Add real ticket text
to `eval_questions.json` whenever a question goes wrong in a demo, so the next run checks it.

An error code now makes a result confident on its own only when it is specific (letters and digits, or
joined like `MFA_PROMPT_LOOP`) and listed in that article's "Error messages". Bare numbers such as `429`
or `365` and plain capital words still move an article up, but must clear the bar.

### Simple steps for employees

Employees never see the raw KB text. The local LLM rewrites each article into at most 5 short,
plain-language steps they can do themselves, and saves them in `easy_steps_cache.json`. The first time an
article is used this takes 10 to 30 seconds; after that it's instant. Before a demo, prepare all of them:

```
python rag_pipeline.py --prepare-employee-steps
```

`--build` clears the saved steps, since articles may have changed; run the command again afterwards.
To change the writing style, edit `EMPLOYEE_STYLE` in `rag_pipeline.py`, delete
`easy_steps_cache.json`, and run the command again. Agents still see the full KB article as written.

## 5. The combined app: dashboard, agent screen and employee chat

```
uvicorn app:app --port 8000
```

Open http://localhost:8000. One page, three views (tabs at the top). Calls are simulated inside
the server, so every view and every browser tab sees the same offices, alerts and outages.

**Dashboard** (incident manager): pick an office and a category and press **Start outage**. That
office's tile turns red within a second or two and shows "Known issue". Under the office details,
**Suggested fix** shows the matching KB article, its workarounds, and the exact notice employees in that
office are seeing. Press **End outage** and the notice changes to "Resolved"; it stays until you press
**Reset**. Starting an outage also switches the agent screen and the employee chat to that office.

For the demo, employee notices are published automatically. In production, the incident manager would
approve them before employees see them, as described in the governance assessment.

**Agent screen**: type a headline such as "Can't open shared drive", then add detail such as "it keeps
asking for my password since I changed it". The best match switches from KB00017 to KB00018 and
the screen says why. If the caller's office has a known or recently resolved outage, a notice appears at the top.
**Submit ticket** adds the call to the dashboard under the matching category.

**Employee chat**: choose the employee's office. The chat shows what people there are asking right
now and simple steps (written by the local LLM) for the matching KB articles. During an outage it automatically shows a
known-issue notice with the steps; after the outage ends, a resolved notice, until reset. Typing a question finds the best article and replies with its simple steps. **Talk to an agent** adds a call to the dashboard.

Employees see simple steps the local LLM writes from each article; the prompt tells it to leave out
anything only IT staff can do. That is a writing-style control, not access control: for real users,
IT-only content should be filtered out before the model sees it, as the governance assessment notes. Suggestions refresh every 15 simulated minutes, or right away when the office's status
changes.

## 6. Open WebUI chat

Keep the server from step 5 running.

- **Open WebUI installed with pip** (`pip install open-webui`, then `open-webui serve`; needs Python 3.11):
  go to Admin Panel > Settings > Connections > OpenAI API, add `http://localhost:8000/v1`, and put any text as the API key.
- **Open WebUI in Docker:** same place, but use `http://host.docker.internal:8000/v1`.

Start a new chat and pick a model: **incident-kb-agent** for technical answers or
**incident-kb-employee** for plain-language answers. Both use the same KB search, with sources listed at the end. Don't upload the KB files to Open WebUI's own Knowledge feature as well; that
would give it a second, separate index.

## Adding the past incidents later

Put incident files in `Documents\` and give their chunks `doc_type: "incident"` in `build_index()`.
Keep KB articles ranked first and label incident matches "past incident, not an approved fix",
matching the governance controls.

## Troubleshooting

- **"No vector store found":** run `python rag_pipeline.py --build` first.
- **Connection errors:** make sure Ollama is running (`ollama list` should answer).
- **Open WebUI doesn't show the incident-kb models:** check http://localhost:8000/v1/models in a browser, and use the Docker address if Open WebUI runs in Docker.
- **Slow answers:** suggestions don't use the LLM and should be quick. Employee steps are slow only the first time per article; run `--prepare-employee-steps` before a demo.
- **"Simple steps aren't available right now":** Ollama isn't running or `llama3.2:3b` isn't pulled.
