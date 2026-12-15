# Gemini function calling: order lookup

This example shows a tool call end to end. The model receives a JSON
schema for `lookup_order_status`, decides to request that function, and returns
structured arguments. The Python program runs the function against six fake
orders and sends the result back. Gemini then writes a natural-language answer.

## 1. Get a Gemini API key

Create a key in [Google AI Studio](https://aistudio.google.com/app/apikey). Free
tier availability depends on the account and project.

## 2. Install dependencies

Python 3.10 or newer is recommended. From this folder, create and activate a
virtual environment, then install the pinned SDK and dotenv package:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 3. Add your key and run

Put your key after `GEMINI_API_KEY=` in `.env`, then run:

```powershell
python main.py
```

The script asks for an order ID, then prints the first response as raw JSON,
the function name and arguments, the local function result, and Gemini's final
response. Try `A123` for a known order or `Z999` for an unknown one. `.env` is
ignored by Git so the key is not committed.

The dictionary is only sample data; this project does not connect to a real
store or shipment service.
