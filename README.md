# frontdesk-agent

An AI receptionist for a (fictional) clinic. It answers questions in a chat, in the patient's language, shows the real openings and books the visit in Postgres. Two people can ask for the same slot at the same moment: one gets it, the other is told so and gets new options.

**Live demo:** https://frontdesk-agent.onrender.com

Python, FastAPI, Groq tool calling, Postgres, one HTML page without a build step.

## How a message is handled

```
browser ──> /chat ──> limits ──> emergency check ──> model + live openings ──> code validates ──> Postgres
                                  (no model)          show_times                                 UNIQUE(starts_at)
                                                      book_appointment
```

**The model talks, the code owns the calendar.** The model reads the live openings and picks what to show. Every time it picks is checked against the database before it becomes a button, and the confirmation card is built from the row that was saved, never from model text.

**Tool arguments are untrusted input.** The time has to exist in the clinic calendar, and the name has to be one the patient typed. Models like to fill a required field with "John Doe".

**Double booking is the database's job.** A `UNIQUE` constraint and `ON CONFLICT DO NOTHING`, tested with eight simultaneous requests for one slot.

**One model call for most messages, two for a booking.** The second call words the outcome, which the model cannot know before the insert. Answers usually take 1 to 2 seconds.

**Free quotas run out, so there is a chain.** Three models, each with its own quota. An error, an empty answer or a rate limit goes to the next one; if all are at their per-minute limit, it waits a few seconds for the first to reset. If everything fails, the patient is told so and gets the phone number.

**Emergencies skip the model.** Chest pain, trouble breathing or self-harm in English, Spanish or Portuguese get a fixed 911 / 988 answer, even when the quota is gone.

## Run it

```
python -m venv .venv && .venv/Scripts/activate     # bin/activate on macOS and Linux
pip install -r requirements.txt
cp .env.example .env                               # free Groq key and free Neon database
uvicorn main:app --reload
```

Tests use a throwaway database and never call the model:

```
docker run -d --rm -p 127.0.0.1:55432:5432 -e POSTGRES_PASSWORD=dev postgres:17-alpine
pip install pytest && pytest
```

Deploy: `render.yaml` is a Render blueprint. Set the repository variable `APP_URL` so the `wake` workflow can wake the free instance every morning.

## What this demo does not do

- Cancel or reschedule. Without a login, anyone could cancel someone else's visit, so it hands over the phone number.
- Send email, or store anything beyond name, service and time. Rows are deleted 30 days after the visit.
- Claim HIPAA compliance. Real patient data would need a different hosting and contract setup.
- Share limits between instances. Visitor limits live in memory, which is enough for one.
