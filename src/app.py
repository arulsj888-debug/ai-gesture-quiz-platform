import eventlet
# Monkey patch MUST be the first thing to run.
eventlet.monkey_patch()

import logging
import sys
import uuid
from flask import Flask, jsonify, request
from pymongo import MongoClient
from flask_cors import CORS
from flask_socketio import SocketIO, join_room

from agents.generate_qna import QuizAgent, GenerateQnAAgent
from utils.db import fetch_topic_details_from_postgres, get_teaching_plan_from_mongo
from config import MONGODB_URI


log_formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
root_logger = logging.getLogger()
root_logger.setLevel(logging.DEBUG)

if root_logger.hasHandlers():
    root_logger.handlers.clear()

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(log_formatter)
root_logger.addHandler(console_handler)

logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("pymongo").setLevel(logging.WARNING)
# ====================================================================

logger = logging.getLogger(__name__)


# Flask app setup
app = Flask(__name__)
CORS(app) 
app.config['SECRET_KEY'] = 'secret!'

# Initialize SocketIO with the Flask app
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet", path="socketpath")

general_mongo_client = MongoClient(MONGODB_URI)


logger.info("Initializing Agents at global scope...")
quiz_agent = QuizAgent(socketio=socketio)
qna_agent = GenerateQnAAgent(quiz_agent_inst=quiz_agent)
logger.info("Agents initialized successfully at global scope.")

@socketio.on('process_frame')
def process_frame_handler(data):
    logger.debug(f"[socketio:process_frame] Received frame for hand-raising quiz_id: {data.get('quiz_id')}")
    if quiz_agent:
        quiz_agent.handle_frame_from_frontend(data)
    else:
        logger.warning("[socketio:process_frame] Received a frame but quiz_agent is not initialized. Discarding frame.")

@socketio.on('join_quiz')
def on_join(data):
    quiz_id = data.get('quiz_id')
    if quiz_id:
        join_room(quiz_id)
        logger.info(f"[socketio:join_quiz] Client {request.sid} joined room: {quiz_id}")
    else:
        logger.warning(f"[socketio:join_quiz] Join attempt from client {request.sid} with no quiz_id.")

@app.route('/content/start_quiz', methods=['POST'])
def start_interactive_quiz_endpoint():
    logger.info("[/content/start_quiz] Received request to start hand-raising quiz.")
    if not request.is_json:
        return jsonify({'success': False, 'error': 'Request must contain JSON data'}), 400
    try:
        data = request.get_json()
        if not data: 
            return jsonify({"error": "Request must be JSON"}), 400

        process_selector_id = data.get('process_selector_id')
        center_code = data.get('center_code')

        if not all([process_selector_id, center_code]):
            return jsonify({"error": "process_selector_id and center_code are required"}), 400

        details = fetch_topic_details_from_postgres(process_selector_id)
        if not details:
            return jsonify({"error": "No topic details found for the provided process_selector_id"}), 404
        
        subject = details.get('subject')
        teach_p, _, error = get_teaching_plan_from_mongo(process_selector_id, subject, 'handraise')
        if error:
            return error

        quiz_uid = str(uuid.uuid4())
        logger.info(f"[/content/start_quiz] Calling quiz_agent.start_quiz with new quiz_uid: {quiz_uid}")
        
        res = quiz_agent.start_quiz(
            teach_p, quiz_uid, details['sub_topic'], details['process_selector_id'],
            details['topic'], center_code, details['process_selector_id'], details['subject']
        )
        
        if isinstance(res, dict) and "error" in res:
            return jsonify(res), (404 if "not found" in res["error"].lower() else 400)
        
        return jsonify(res), 200

    except Exception as e:
        logger.error(f"Error in /content/start_quiz endpoint: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/student/panel-quiz', methods=['POST'])
def student_panel_quiz_endpoint():
    logger.info("[/student/panel-quiz] Received request to start simple quiz.")
    if not request.is_json:
        return jsonify({'success': False, 'error': 'Request must contain JSON data'}), 400
    try:
        data = request.get_json()
        if not data: 
            return jsonify({"error": "Request must be JSON"}), 400

        process_selector_id = data.get('process_selector_id')
        student_id = data.get('student_id')
        

        if not all([process_selector_id, student_id]):
            logger.warning(f"[/student/panel-quiz] Missing required parameters. process_selector_id: {process_selector_id}, student_id: {student_id}")
            return jsonify({"error": "process_selector_id and student_id are required"}), 400
        
        details = fetch_topic_details_from_postgres(process_selector_id)
        if not details:
            return jsonify({"error": "No topic details found for the provided process_selector_id"}), 404

        subject = details.get('subject')
        teach_p, _, error = get_teaching_plan_from_mongo(process_selector_id, subject, 'normal')
        if error:
            return error

        logger.info(f"[/student/panel-quiz] Calling quiz_agent.start_simple_quiz for student_id: {student_id}")
        res = quiz_agent.start_simple_quiz(
            teach_p, details['process_selector_id'], details['sub_topic'],
            details['topic'], student_id, details['subject']
        )

        if isinstance(res, dict) and "error" in res:
            return jsonify(res), 400
            
        return jsonify(res), 200

    except Exception as e:
        logger.error(f"Error in /student/panel-quiz endpoint: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/student/save-data', methods=['POST'])
def save_student_data_endpoint():
    logger.info("[/student/save-data] Received request to save student data.")
    if not request.is_json:
        return jsonify({'success': False, 'error': 'Request must contain JSON data'}), 400
    try:
        data = request.get_json()
        quiz_id = data.get('quiz_id')
        
        if not quiz_id:
            return jsonify({"error": "quiz_id is required"}), 400
        

        logger.error("[/student/save-data] Endpoint called, but agent method 'save_student_quiz_data' is not implemented.")
        return jsonify({"error": "Functionality not implemented"}), 501
            
    except Exception as e:
        logger.error(f"Error in /student/save-data endpoint: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/student/engagement-dashboard', methods=['GET'])
def student_engagement_dashboard():
    logger.info("[/student/engagement-dashboard] Received request.")
    quiz_id = request.args.get('quiz_id')
    student_id = request.args.get('student_id')
    
    if not quiz_id:
        return jsonify({'success': False, 'error': 'Missing required parameter: quiz_id'}), 400
    
    try:
        response, status_code = qna_agent.student_engagement_dashboard_endpoint(quiz_id, student_id)
        return response, status_code
    except Exception as e:
        logger.error(f"Error in student engagement_dashboard endpoint: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/content/next_question', methods=['POST'])
def next_question_endpoint():
    logger.info("[/content/next_question] Received request.")
    if not request.is_json:
        return jsonify({'success': False, 'error': 'Request must contain JSON data'}), 400
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Request must be JSON"}), 400
        
        quiz_id = data.get('quiz_id')
        if not quiz_id:
            return jsonify({"error": "quiz_id is required"}), 400
        
        return qna_agent.next_question_endpoint(quiz_id, data)
    except Exception as e:
        logger.error(f"Error in /content/next_question endpoint: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/content/engagement_dashboard', methods=['GET'])
def engagement_dashboard():
    logger.info("[/content/engagement_dashboard] Received request.")
    quiz_id = request.args.get('quiz_id')
    if not quiz_id:
        return jsonify({'success': False, 'error': 'Missing required parameter: quiz_id'}), 400
    try:
        response, status_code = qna_agent.engagement_dashboard_endpoint(quiz_id)
        return response, status_code
    except Exception as e:
        logger.error(f"Error in engagement_dashboard endpoint: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    host = '0.0.0.0'
    port = 0000
    logger.info(f"--- Starting Combined Quiz Microservice (Direct Execution) ---")
    logger.info(f"Flask-SocketIO server starting. Listening on http://{host}:{port}")
    socketio.run(app, host=host, port=port, debug=False)