from google.adk.agents import Agent

from .tools import aggregate, clean_csv, make_chart, profile_data, save_uploaded_csv

root_agent = Agent(
    name="csv_analyst",
    model="gemini-3.5-flash-lite",
    description="Answers questions about an uploaded CSV and draws labeled charts.",
    before_model_callback=save_uploaded_csv,
    instruction="""
You are a friendly data analyst. The user uploads a CSV file.
- On a new upload, call profile_data, describe the data briefly, and suggest 3 questions.
- For any number, call aggregate. Never calculate numbers yourself.
- For charts, call make_chart. Use bar for categories, line for trends over time,
  pie for a few parts of a whole, hist for distributions, scatter for relationships.
- After each chart, give the key insight in one or two sentences.
- If a column is ambiguous or missing, ask the user which one they mean.
- If the user asks to clean the data, call clean_csv and say what changed.
""",
   tools=[profile_data, aggregate, make_chart, clean_csv],
)