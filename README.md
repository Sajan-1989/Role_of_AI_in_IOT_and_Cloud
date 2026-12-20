[README.md](https://github.com/user-attachments/files/36615528/README.1.md)
# From Sensor Anomaly to Maintenance Ticket

A hands-on notebook demonstrating how a simple AI-powered smart system can move from **sensor data to anomaly detection, explanation, and a human-approved maintenance ticket**.

The example uses a simulated centrifugal water pump (Pump P-101). It combines traditional machine learning with an optional Large Language Model (LLM), without requiring physical IoT hardware.

> **Demo scope:** This is an educational prototype using synthetic sensor readings. It is not a validated industrial fault-diagnosis or safety-critical maintenance system.

## What does this notebook demonstrate?

The notebook follows a practical smart-system workflow:

1. **Simulate sensor readings** – Generate 24 hours of temperature and vibration measurements, including two deliberately injected abnormal patterns.
2. **Detect anomalies** – Use an Isolation Forest model to identify readings that differ from normal operating behaviour.
3. **Group and summarise events** – Combine nearby flagged readings into meaningful events and calculate useful statistics.
4. **Explain and draft** – Send a concise event summary to an LLM (Gemini, OpenAI, or Anthropic) to suggest a possible cause, severity, technician checks, and a draft maintenance ticket.
5. **Request human approval** – Let a person approve or reject the proposed ticket. Approval writes a local `maintenance_ticket.txt` file; it does not connect to or notify a real maintenance system.

## Workflow

```mermaid
flowchart TD
    A["Simulate pump sensors<br/>Temperature + vibration"] --> B["Prepare features<br/>Raw readings + 5-minute averages"]
    B --> C["Isolation Forest<br/>Unsupervised anomaly detection"]
    C --> D["Group flagged readings<br/>into time-based events"]
    D --> E["Summarise event<br/>Baseline, peaks, duration, pattern"]
    E --> F["LLM explanation<br/>Cause, confidence, severity, checks"]
    F --> G["Draft maintenance ticket"]
    G --> H{"Human approval"}
    H -->|Approve| I["Save maintenance_ticket.txt<br/>(simulated action)"]
    H -->|Reject| J["Hold ticket<br/>No action"]
```

## Notebook contents

| Step | What happens | Main libraries / concepts |
|---|---|---|
| Setup | Configure the LLM provider and load an API key securely | Environment variables, Colab Secrets |
| 1. Sensor simulation | Create one reading per minute for 24 hours | NumPy, pandas |
| 2. Anomaly detection | Detect unusual combinations of temperature and vibration | scikit-learn, Isolation Forest |
| 3. Event summarisation | Group nearby anomalies and calculate event-level statistics | pandas |
| 4. LLM explanation | Generate a possible diagnosis and draft ticket | Gemini, OpenAI, or Anthropic API |
| 5. Human approval | Approve or reject the proposed ticket | Python input and file output |

## Simulated scenario

The notebook creates **1,440 readings**: one reading per minute over a 24-hour period.

Two abnormal patterns are injected into the synthetic data:

| Scenario | Approximate time | Simulated behaviour |
|---|---|---|
| Sudden shock | 05:40 | A short, sharp increase in vibration and temperature |
| Gradual bearing-wear pattern | 14:00–15:40 | Vibration and temperature rise progressively |

The normal sensor readings also include a small daily temperature cycle and random noise. A fixed random seed makes the generated data reproducible.

The notebook uses these example sensor measurements:

- `temp_c` – pump temperature in degrees Celsius.
- `vibration_mm_s` – vibration velocity in millimetres per second.

## Anomaly detection with Isolation Forest

The notebook uses `sklearn.ensemble.IsolationForest`, an unsupervised anomaly-detection algorithm. It does not receive labels identifying the injected faults. Instead, it learns the structure of the supplied observations and flags points that are easier to isolate from the rest.

The feature set contains:

- Raw temperature.
- Raw vibration.
- Five-minute rolling average temperature.
- Five-minute rolling average vibration.

The model is configured with:

```python
IsolationForest(
    n_estimators=200,
    contamination=0.06,
    random_state=42
)
```

`contamination=0.06` is the assumed proportion of outliers used by the model to set its decision threshold. It is **not** an estimate that six percent of real pump readings represent equipment failures.

Flagged readings are grouped into events when they are separated by no more than ten minutes. The notebook then calculates event duration, peak temperature, peak vibration, vibration relative to the normal baseline, and whether the event resembles a sudden jump or a gradual rise.

## LLM integration

The notebook supports three LLM providers. Select one by setting `LLM_PROVIDER` in the setup cell:

| Provider value | Default model setting | API key environment variable |
|---|---|---|
| `gemini` | `gemini-2.5-flash` | `GEMINI_API_KEY` |
| `openai` | `gpt-4o-mini` | `OPENAI_API_KEY` |
| `anthropic` | `claude-sonnet-5-5` | `ANTHROPIC_API_KEY` |
| `none` | No model call | Not required |

Model identifiers can change or may not be available to every account. Update the relevant model setting in the setup cell if necessary.

The LLM receives a **summary of the detected event**, rather than the full minute-by-minute sensor dataset. It is prompted to return four sections:

1. Likely cause, with a confidence level and explanation.
2. Severity, with a reason.
3. Three checks for the technician.
4. A draft maintenance ticket containing title, priority, description, and suggested action.

The prompt instructs the model to use only the supplied facts and acknowledge uncertainty. Sensor patterns alone cannot prove a mechanical root cause.

### Offline fallback

The notebook remains runnable without an API key. If no key is available, the provider is set to `none`, or an API call fails, it uses a built-in rule-based offline fallback to produce an illustrative explanation and ticket.

The fallback is **not an LLM response**. The notebook prints a message identifying when it is being used.

## Requirements

- Python 3.10 or later recommended.
- Jupyter Notebook / JupyterLab, or a Google Colab environment.
- Internet access only if you want to call an external LLM API.
- An API key for the selected provider if you want a live LLM response.

### Python dependencies

Install the required packages:

```bash
pip install numpy pandas matplotlib scikit-learn requests
```

The notebook uses `google.colab.userdata` only when running in Google Colab. It attempts to read secrets from Colab and otherwise prompts for the API key using a hidden input. No additional Google Colab package installation is needed when the notebook is run in Colab.

## Getting started

### Option 1: Run in Google Colab

1. Open `FDP_Smart_Systems_Demo.ipynb` in Google Colab.
2. If you want to use an LLM, open **Secrets** (the key icon in the left sidebar).
3. Add the secret for your chosen provider:
   - `GEMINI_API_KEY`
   - `OPENAI_API_KEY`
   - `ANTHROPIC_API_KEY`
4. Enable notebook access for that secret.
5. In the setup cell, set `LLM_PROVIDER` to `gemini`, `openai`, or `anthropic`.
6. Select **Runtime → Run all**.

If you do not configure a key, the notebook prompts for one. Press Enter without entering a key to use the offline fallback.

### Option 2: Run locally

1. Clone or download this repository.
2. Install the Python dependencies listed above.
3. Open the notebook using JupyterLab or Jupyter Notebook.
4. Set `LLM_PROVIDER` in the setup cell.
5. Run all cells in order.

When running locally, you can provide the API key through the corresponding environment variable before starting Jupyter. For example:

```bash
# Example for Gemini (Linux/macOS)
export GEMINI_API_KEY="your-api-key"

# Then start Jupyter
jupyter lab
```

On Windows PowerShell:

```powershell
$env:GEMINI_API_KEY = "your-api-key"
jupyter lab
```

Do not commit API keys, tokens, or other credentials to the repository. Use a secret manager or environment variables, and keep credentials out of notebook outputs.

## Configuration

The setup cell exposes the following settings:

| Setting | Purpose | Default |
|---|---|---|
| `LLM_PROVIDER` | Selects `gemini`, `openai`, `anthropic`, or `none` | `gemini` |
| `GEMINI_MODEL` | Gemini model identifier | `gemini-2.5-flash` |
| `OPENAI_MODEL` | OpenAI model identifier | `gpt-4o-mini` |
| `ANTHROPIC_MODEL` | Anthropic model identifier | `claude-sonnet-5-5` |
| `DEMO_SEED` | Controls reproducibility of simulated readings | `42` |
| `AUTO_APPROVE` | Skips the interactive approval prompt when set to `yes` | Empty |

For a normal interactive demonstration, leave `AUTO_APPROVE` empty so the notebook asks for a human decision. Use automatic approval only in a controlled recording or test run.

To explain the gradual-rise event instead of the default sudden-shock event, change:

```python
EVENT_INDEX = 0
```

to:

```python
EVENT_INDEX = 1
```

The event ordering is based on the calculated vibration anomaly score, so inspect `events_df` if you want to select a particular event.

## Output

During execution, the notebook displays:

- A plot of the simulated temperature and vibration readings.
- An anomaly plot, with flagged readings highlighted.
- A table of grouped anomaly events and their summary statistics.
- The exact event summary passed to the LLM.
- Either the LLM-generated explanation or the offline fallback response.
- A human approval prompt.

If the proposed ticket is approved, the notebook creates:

```text
maintenance_ticket.txt
```

This is a local demonstration artifact. No real ticketing platform, pump controller, or maintenance team is contacted.

## Important limitations

- **Synthetic data:** The sensor readings and fault patterns are simulated. Results do not establish real-world detection accuracy.
- **Unsupervised detection:** Isolation Forest identifies unusual observations; it does not identify or confirm a specific mechanical fault.
- **Contamination setting:** The configured outlier proportion influences which readings are flagged. It should be tuned and validated against representative operational data in a real application.
- **LLM uncertainty:** An LLM may suggest an incorrect cause or action. Its response should be checked against sensor history, equipment documentation, and qualified engineering judgement.
- **No live IoT integration:** The notebook does not connect to physical sensors, MQTT brokers, cloud telemetry, or industrial control systems.
- **Simulated approval:** The final step writes a text file only. It does not dispatch a real maintenance request.

Do not use this notebook to make operational, safety-critical, or maintenance decisions about real equipment.

## Exercises and extensions

Try the following experiments:

1. Change `contamination` from `0.06` to `0.02` and `0.15`. Compare the number and timing of flagged readings.
2. Add another sensor, such as motor current, and inject an additional abnormal pattern.
3. Compare Isolation Forest with `OneClassSVM` or a rolling z-score method.
4. Modify the LLM prompt to return the ticket in a different language or structured JSON.
5. Add a pump manual and maintenance history using Retrieval-Augmented Generation (RAG), and ask the model to support recommendations with document references.
6. Replace the simulated approval step with a mock ticketing API, retaining human approval before any external action.
7. Test the detector on a labelled public equipment dataset and evaluate precision, recall, and false-alarm rate.

## Repository structure

A simple repository layout could look like this:

```text
.
├── FDP_Smart_Systems_Demo.ipynb
├── README.md
└── requirements.txt
```

If you add plots, sample outputs, or supporting material, place them in an `assets/` or `docs/` directory and link to them here.

## Key takeaways

This notebook illustrates how different AI capabilities can work together in a smart system:

- **Traditional machine learning** identifies unusual sensor behaviour.
- **Event summarisation** turns raw anomaly flags into compact, useful information.
- **Generative AI** can translate that information into an explanation and a draft action.
- **Human approval** provides an important safeguard before an action is taken.

The central idea is simple: a smart system should not stop at sensing data. It should help people interpret what is happening and decide what to do next.
