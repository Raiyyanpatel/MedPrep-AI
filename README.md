# MedPrep AI — Hospital Preparation Assistant

MedPrep AI is a multi-agent healthcare AI assistant designed to help patients prepare for hospitalization. It leverages LangChain and LangGraph to route user queries to specialized AI agents, providing accurate and contextual information based on the stage of the patient's hospital journey.

## Features

- **Admission Specialist**: Handles queries about required documents, registration, insurance, and the admission process.
- **Surgery Prep Specialist**: Provides instructions on what to carry, fasting rules, day-of-surgery timelines, and pre-op preparations.
- **Discharge Specialist**: Guides through the discharge process, billing, medication counseling, and receiving medical clearance.
- **Follow-up Specialist**: Offers information on post-hospitalization care, scheduled follow-ups, wound care, and warning signs.
- **Supervisor Agent**: A central routing agent that intelligently identifies the user's intent and delegates the query to the most appropriate specialist agent.
- **Interactive Web Interface**: A clean, modern HTML/CSS/JS frontend powered by a Flask backend.

## Tech Stack

- **Backend**: Python, Flask
- **AI Framework**: LangChain, LangGraph
- **LLM**: OpenAI `gpt-4o-mini`
- **Frontend**: HTML5, Vanilla JavaScript, CSS3

## File Structure

- `agents.py`: Contains the LangChain/LangGraph logic, specialized agent system prompts, and state management.
- `app.py`: Flask API server that exposes the multi-agent logic as REST endpoints.
- `requirements.txt`: Python package dependencies.
- `static/`: Contains the frontend assets (`index.html`, `style.css`, `script.js`).
- `.env`: Holds the `OPENAI_API_KEY`.

## Setup Instructions

1. **Navigate to the Directory**:
   Ensure you are in the project root folder (`healthcare`).

2. **Create a Virtual Environment (Optional but Recommended)**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**:
   Create a `.env` file in the root directory (if not already present) and add your OpenAI API key:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```

5. **Run the Application**:
   Start the Flask web server:
   ```bash
   python app.py
   ```
   Alternatively, you can interact with the multi-agent system directly in the terminal by running:
   ```bash
   python agents.py
   ```

6. **Access the Web Interface**:
   Open your preferred web browser and navigate to `http://localhost:5000` to interact with MedPrep AI.
