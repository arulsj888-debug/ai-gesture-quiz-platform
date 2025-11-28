import json
import logging
import random
import uuid
import re
import cv2
import base64
import numpy as np
from datetime import datetime, timezone, date
import psycopg2
from openai import OpenAI
from pymongo import MongoClient
from bson import ObjectId
from cvzone.HandTrackingModule import HandDetector as CvzoneHandDetector
from insightface.app import FaceAnalysis
import threading
import queue
from typing import Dict, List
import warnings
import onnxruntime as ort

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning, module="insightface.utils.transform")

from config import (
    OPENAI_API_KEY, OPENAI_MODEL, SPECIFIC_DATABASE_NAME,
    SPECIFIC_RESPONSES_COLLECTION_NAME,
    STUDENT_QUIZ_DATABASE_NAME, STUDENT_QUIZ_SESSIONS_COLLECTION_NAME,
    POSTGRES_USER, POSTGRES_PASSWORD,
    POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB, SCHEMA, 
    MONGODB_URI
)
from utils.db import (
    store_quiz_event_to_postgres, 
    fetch_student_details_from_postgres
)

logger = logging.getLogger(__name__)


class HandDetectionAgent:
    MIN_FACE_AREA_PX = 200
    def __init__(self):
        logger.info("[HandDetectionAgent] Initializing...")
        self.cvzone_detector = CvzoneHandDetector(staticMode=False, detectionCon=0.2, maxHands=20)
        available_providers = ort.get_available_providers()
        self._use_cuda = 'CUDAExecutionProvider' in available_providers
        logger.info(f"[HandDetectionAgent] Initializing InsightFace. Using CUDA: {self._use_cuda}")
        self._face_app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider' if self._use_cuda else 'CPUExecutionProvider'], allowed_modules=['detection','recognition'])
        self._face_app.prepare(ctx_id=0, det_size=(320,320))
        self.stored_data, self.total_students = {}, 0
        self.pg_conn_params = {"dbname": POSTGRES_DB, "user": POSTGRES_USER, "password": POSTGRES_PASSWORD, "host": POSTGRES_HOST, "port": POSTGRES_PORT}
        logger.info("[HandDetectionAgent] Initialization complete.")

    def update_student_data(self, quiz_context_id, center_code):
        logger.info(f"[HandDetectionAgent] Updating student data for quiz '{quiz_context_id}' and center '{center_code}'.")
        self.stored_data = self.fetch_student_data_from_postgres(center_code)
        self.total_students = len(self.stored_data)
        if self.stored_data:
            logger.info(f"[HandDetectionAgent] Loaded {self.total_students} student embeddings for center '{center_code}'.")
        else:
            logger.warning(f"[HandDetectionAgent] No student embeddings found for center '{center_code}'.")

    def fetch_student_data_from_postgres(self, center_code):
        data = {}
        try:
            with psycopg2.connect(**self.pg_conn_params) as conn:
                with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
                    query = f"""
                        SELECT 
                            id, 
                            first_name,
                            last_name,
                            batch_id, 
                            center_code,
                            dob,
                            gender,
                            grade,
                            nationality,
                            age,
                            student_email,
                            student_face_embedding 
                        FROM {SCHEMA}.students 
                        WHERE center_code = %s AND student_face_embedding IS NOT NULL AND student_face_embedding != '' AND student_face_embedding != '[]';
                    """
                    cur.execute(query, (center_code,))
                    for row in cur.fetchall():
                        try:
                            emb_str = row['student_face_embedding']
                            if emb_str.startswith("{'"): emb_str = emb_str.replace("'", '"')
                            emb_data = json.loads(emb_str)
                            student_embeddings = {}
                            if isinstance(emb_data, dict):
                                for pose, emb in emb_data.items():
                                    if emb and isinstance(emb, list) and len(emb) == 512:
                                        student_embeddings[pose] = np.array(emb, dtype=np.float32)
                            elif isinstance(emb_data, list):
                                if len(emb_data) > 0 and isinstance(emb_data[0], list) and len(emb_data[0]) == 512:
                                    student_embeddings['front'] = np.array(emb_data[0], dtype=np.float32)
                                elif len(emb_data) == 512:
                                     student_embeddings['front'] = np.array(emb_data, dtype=np.float32)
                            
                            if student_embeddings:
                                profile_data = dict(row)
                                del profile_data['student_face_embedding']
                                profile_data['embeddings'] = student_embeddings
                                
                                if profile_data.get('dob') and isinstance(profile_data['dob'], date):
                                    profile_data['dob'] = profile_data['dob'].isoformat()
                                
                                data[str(row['id'])] = profile_data

                        except Exception as e:
                            logger.error(f"Error processing embedding/profile for student {row['id']}: {e}")
        except Exception as e:
            logger.error(f"PostgreSQL error fetching student data: {e}", exc_info=True)
        return data

    def identify_student(self, face_embedding):
        if not self.stored_data or face_embedding is None or face_embedding.size == 0: return None
        live_emb = face_embedding.reshape(1, -1)
        live_norm = np.linalg.norm(live_emb)
        if live_norm == 0: return None
        best_id, best_sim = None, 0.5
        best_profile = None
        for s_id, profile in self.stored_data.items():
            for stored_pose_emb in profile.get('embeddings', {}).values():
                stored_norm = np.linalg.norm(stored_pose_emb)
                if stored_norm > 0:
                    sim = float(np.dot(live_emb, stored_pose_emb.reshape(-1, 1)) / (live_norm * stored_norm))
                    if sim > best_sim:
                        best_sim = sim
                        best_profile = profile
        return best_profile

    def detect(self, frame):
        faces = self._face_app.get(frame)
        qualified_faces = [f for f in faces if f.det_score > 0.5 and (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) >= self.MIN_FACE_AREA_PX]
        if not qualified_faces: return {'detected': False, 'detections': []}
        cvzone_hands, _ = self.cvzone_detector.findHands(frame, draw=False)
        if not cvzone_hands: return {'detected': False, 'detections': []}
        detections = []
        for face in qualified_faces:
            student_profile = self.identify_student(face.embedding)
            if student_profile:
                fx1, fy1, fx2, fy2 = face.bbox
                fcx, fcy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
                for hand in cvzone_hands:
                    lmList = hand.get('lmList')
                    if lmList and len(lmList) > 8 and lmList[8][1] < lmList[0][1]:
                        hx, hy = lmList[8][0], lmList[8][1]
                        if hy < fcy + (fy2 - fy1) * 0.5 and abs(hx - fcx) < (fx2 - fx1) * 1.5:
                            detections.append(student_profile)
                            break
        return {'detected': bool(detections), 'detections': detections}


class HandRaiseQuizSession:
    def __init__(self, quiz_id, quiz_doc, quiz_agent, socketio):
        self.quiz_id = quiz_id
        self.quiz_agent = quiz_agent
        self.socketio = socketio
        self.state = {
            'questions': quiz_doc['questions'],
            'current_question_index': 0,
            'responded_this_q': set()
        }
        
        logger.info(f"[Session:{self.quiz_id}] Initializing its own HandDetectionAgent.")
        self.hand_detector = HandDetectionAgent()
        self.hand_detector.update_student_data(self.quiz_id, quiz_doc['center_code'])
        self.frame_queue = queue.Queue()
        self.is_active = True
        self.processing_thread = threading.Thread(target=self._frame_processor_worker, daemon=True)
        self.processing_thread.start()
        logger.info(f"[Session:{self.quiz_id}] Frame processing worker started.")

    def _frame_processor_worker(self):
        while self.is_active:
            try:
                data = self.frame_queue.get(timeout=1)
                if data is None: break
                self._process_single_frame_logic(data)
                self.frame_queue.task_done()
            except queue.Empty: continue
            except Exception as e: logger.error(f"Error in worker for quiz {self.quiz_id}: {e}", exc_info=True)
    
    def add_frame_to_queue(self, data):
        if self.is_active: self.frame_queue.put(data)

    def stop_processing(self):
        self.is_active = False
        if self.processing_thread.is_alive():
            self.frame_queue.put(None)
            self.processing_thread.join(timeout=2)

    def _process_single_frame_logic(self, data: dict):
        try:
            frame_b64, option_char, response_time_sec = data['frame'], data['option_char'], data['response_time_seconds']
            img_data = base64.b64decode(frame_b64.split(',')[1])
            frame = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None: return
        except Exception: return

        det_res = self.hand_detector.detect(frame)
        if not det_res['detected']: return

        q_idx = self.state['current_question_index']
        correct_answer_key = self.state['questions'][q_idx]['correct_answer_key']

        for student_profile in det_res['detections']:
            s_id = student_profile.get('id')
            if s_id and s_id not in self.state['responded_this_q']:
                self.state['responded_this_q'].add(s_id)
                is_corr = (option_char == correct_answer_key)
                
                full_name = f"{student_profile.get('first_name', '')} {student_profile.get('last_name', '')}".strip()
                self.socketio.emit('hand_raised', {'quiz_id': self.quiz_id, 'option': option_char, 'student_name': full_name, 'response_time_seconds': round(response_time_sec, 2), 'is_correct': is_corr}, to=self.quiz_id)
                
                answer_doc = {
                    "question_id": q_idx + 1, "option_chosen": option_char, "is_correct": is_corr, 
                    "response_time_seconds": round(response_time_sec, 2), "timestamp": datetime.now(timezone.utc).isoformat()
                }

                participant_profile = {
                    "user_id": s_id, "first_name": student_profile.get('first_name'), "last_name": student_profile.get('last_name'),
                    "batch_id": student_profile.get('batch_id'), "center_code": student_profile.get('center_code'),
                    "dob": student_profile.get('dob'), "gender": student_profile.get('gender'),
                    "grade": student_profile.get('grade'), "nationality": student_profile.get('nationality'),
                    "age": student_profile.get('age'), "student_email": student_profile.get('student_email'),
                }
                self.quiz_agent._save_handraise_response(self.quiz_id, s_id, participant_profile, answer_doc)

class QuizAgent:
    def __init__(self, socketio=None):
        logger.info("[QuizAgent] Initializing...")
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.socketio = socketio
        self.active_handraise_sessions: Dict[str, HandRaiseQuizSession] = {}

        try:
            self.mongo_client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
            self.mongo_client.admin.command('ping')
        except Exception as e:
            logger.error(f"[QuizAgent] Failed to connect to MongoDB: {e}", exc_info=True)
            raise
        self.handraise_quiz_db = self.mongo_client[SPECIFIC_DATABASE_NAME]
        self.student_quiz_db = self.mongo_client[STUDENT_QUIZ_DATABASE_NAME]
        logger.info("[QuizAgent] Initialization complete.")

    def handle_frame_from_frontend(self, data):
        quiz_id = data.get('quiz_id')
        session = self.active_handraise_sessions.get(quiz_id)
        if session:
            session.add_frame_to_queue(data)
        else:
            logger.warning(f"[QuizAgent] Received frame for non-existent quiz_id: {quiz_id}.")

    def _save_handraise_response(self, quiz_id, user_id, participant_profile, answer_doc):
        quiz_collection = self.handraise_quiz_db[SPECIFIC_RESPONSES_COLLECTION_NAME]
        
        update_result = quiz_collection.update_one(
            {"quiz_id": quiz_id, "participants.user_id": user_id}, 
            {"$push": {"participants.$.answers": answer_doc}}
        )

        if update_result.matched_count == 0:
            participant_profile['answers'] = [answer_doc]
            quiz_collection.update_one(
                {"quiz_id": quiz_id}, 
                {"$push": {"participants": participant_profile}}
            )
            
    def _aggressive_clean_text(self, text):
        return re.sub(r'\s+', ' ', str(text)).strip()

    def _fetch_existing_questions(self, process_selector_id: str) -> List[str]:
        logger.info(f"[QuizAgent] Fetching existing questions for process_selector_id: {process_selector_id}")
        existing_q_texts = set()
        try:
            handraise_collection = self.handraise_quiz_db[SPECIFIC_RESPONSES_COLLECTION_NAME]
            for doc in handraise_collection.find({"process_selector_id": process_selector_id}, {"questions.text": 1}):
                for q in doc.get('questions', []):
                    if q.get('text'): existing_q_texts.add(q['text'].strip())

            student_quiz_collection = self.student_quiz_db[STUDENT_QUIZ_SESSIONS_COLLECTION_NAME]
            for doc in student_quiz_collection.find({"process_selector_id": process_selector_id}, {"questions.question": 1}):
                for q in doc.get('questions', []):
                    if q.get('question'): existing_q_texts.add(q['question'].strip())
            
            logger.info(f"[QuizAgent] Found {len(existing_q_texts)} unique existing questions.")
            return list(existing_q_texts)
        except Exception as e:
            logger.error(f"[QuizAgent] Error fetching existing questions: {e}", exc_info=True)
            return []

    def generate_questions(self, teaching_plan: str, existing_questions: list, subject: str):
        logger.info(f"[QuizAgent.generate_questions] Attempting to generate 5 new, unique, high-quality questions for {subject}.")
        sys_prompt = f"""
You are an expert AI quiz creator for 10-12th grade students studying {subject.capitalize()}. Your task is to generate EXACTLY 5 high-quality, conceptually challenging multiple-choice questions based on the provided text.

**CRITICAL INSTRUCTIONS:**
1.  **NO REPEATS:** Do NOT generate questions that are semantically similar to the "Existing Questions to AVOID" list.
2.  **VALID JSON ONLY:** Your entire output MUST be a single, valid JSON array `[]`.
3.  **STRICT JSON STRUCTURE:** Each object in the array must have these keys: "question", "options" (list of 4 strings), "correct" (string 'a'/'b'/'c'/'d'), "type" (string).
4.  **CLEAN QUESTIONS:** The "question" string MUST NOT contain the options. For "odd_one_out", put items in the "options" array, not the question text.
"""
        usr_prompt = f"Teaching Plan Content:\n{self._aggressive_clean_text(teaching_plan)}\n\nExisting Questions to AVOID:\n{json.dumps(existing_questions) if existing_questions else 'None'}\n\nGenerate the JSON array of 5 questions now."
        try:
            response = self.client.chat.completions.create(model=OPENAI_MODEL, messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": usr_prompt}], temperature=0.5, max_tokens=2500, response_format={"type": "json_object"})
            content = response.choices[0].message.content.strip()
            data = json.loads(content)
            questions = data.get('questions') or data.get('quiz') or (data if isinstance(data, list) else next((v for v in data.values() if isinstance(v, list)), None))
            if not isinstance(questions, list) or len(questions) < 5: raise ValueError(f"Expected 5 questions, but got {len(questions) if questions else 0}")
            cleaned_questions = []
            for q in questions[:5]:
                if not all(key in q for key in ['question', 'options', 'correct', 'type']) or len(q['options']) != 4: continue
                q['options'] = [re.sub(r'^[A-Da-d][\)\.]\s*', '', opt).strip() for opt in q['options']]
                cleaned_questions.append(q)
            if len(cleaned_questions) < 5: raise ValueError("Generated questions missing required fields.")
            logger.info("Successfully generated and validated 5 new questions.")
            return cleaned_questions
        except Exception as e:
            logger.error(f"[QuizAgent.generate_questions] FAILED: {e}. Using fallback.", exc_info=True)
            return self._generate_fallback_questions()

    def _generate_fallback_questions(self):
        logger.warning("[QuizAgent.generate_questions] Using hardcoded FALLBACK questions.")
        return [
            {"question": "What is the velocity and acceleration of a ball at the highest point of its trajectory when thrown vertically upwards?", "options": ["Velocity is 0, acceleration is 9.8 m/s² downwards.", "Velocity is 0, acceleration is 0.", "Velocity is non-zero, acceleration is 9.8 m/s² downwards.", "Velocity is non-zero, acceleration is 0."], "correct": "a", "type": "mcq"},
            {"question": "According to Lenz's law, the direction of an induced current ______ the change in magnetic flux that produced it.", "options": ["enhances", "opposes", "equals", "ignores"], "correct": "b", "type": "fill_in_the_blanks"},
            {"question": "Which of these is a vector quantity?", "options": ["Work", "Kinetic Energy", "Torque", "Potential Energy"], "correct": "c", "type": "odd_one_out"},
            {"question": "Assertion: A cyclist leans inwards on a curved path. Reason: Leaning provides the necessary centripetal force.", "options": ["Both are true and reason is the correct explanation.", "Both are true but reason is not the correct explanation.", "Assertion is true but reason is false.", "Both are false."], "correct": "a", "type": "assertion_reason"},
            {"question": "Arrange the life stages of a low-mass star: 1) Red Giant, 2) White Dwarf, 3) Stellar Nebula, 4) Main Sequence.", "options": ["3, 4, 1, 2", "4, 3, 1, 2", "3, 1, 4, 2", "4, 1, 2, 3"], "correct": "a", "type": "sequencing"}
        ]
        
    def start_quiz(self, tp, qid, sub_topic, process_selector_id, topic, center_code, _, subject):
        logger.info(f"[QuizAgent.start_quiz] Attempting to start hand-raise quiz {qid} for center {center_code}.")
        try:
            quiz_collection = self.handraise_quiz_db[SPECIFIC_RESPONSES_COLLECTION_NAME]
            # CHANGED: Use 'incomplete' instead of 'abandoned'
            previous = quiz_collection.update_many(
                {"process_selector_id": process_selector_id, "center_code": center_code, "status": "active"},
                {"$set": {"status": "incomplete", "completed_at": datetime.utcnow()}}
            )
            if previous.modified_count > 0:
                logger.warning(f"Marked {previous.modified_count} previous active hand-raise quizzes as incomplete.")

            existing_questions = self._fetch_existing_questions(process_selector_id)
            raw_questions = self.generate_questions(tp, existing_questions, subject)
            formatted_questions = [{"question_id": i + 1, "text": q['question'], "options": [{"key": chr(ord('a') + j), "value": opt} for j, opt in enumerate(q['options'])], "correct_answer_key": q['correct'], "results": None} for i, q in enumerate(raw_questions)]
            
            quiz_doc = {"quiz_id": qid, "process_selector_id": process_selector_id, "topic": topic, "sub_topic": sub_topic, "subject": subject, "center_code": center_code, "status": "active", "created_at": datetime.utcnow(), "participants": [], "questions": formatted_questions}
            quiz_collection.insert_one(quiz_doc)
            
            session = HandRaiseQuizSession(qid, quiz_doc, self, self.socketio)
            if session.hand_detector.total_students == 0:
                 logger.error(f"[QuizAgent] No student data for center {center_code}. Aborting quiz.")
                 session.stop_processing()
                 return {"error": f"No student data found for center code: {center_code}"}
            
            self.active_handraise_sessions[qid] = session
            logger.info(f"[QuizAgent] In-memory session created and 'active' document saved for quiz {qid}.")
            return self.get_current_question(qid)
        except Exception as e:
            logger.error(f"[QuizAgent.start_quiz] Error starting quiz: {e}", exc_info=True)
            return {"error": f"An unexpected error occurred: {str(e)}"}
        
    def get_current_question(self, qid):
        session = self.active_handraise_sessions.get(qid)
        if not session: return {"error": "Quiz session not found."}
        
        idx = session.state['current_question_index']
        if idx >= len(session.state['questions']): return {"message": "Quiz completed!", "quiz_ended": True}
        
        q = session.state['questions'][idx]
        return {"quiz_id": qid, "question_number": q['question_id'], "total_questions": len(session.state['questions']), "question": q['text'], "options": [f"{opt['key'].upper()}) {opt['value']}" for opt in q['options']], "status": "active"}

    def next_question(self, qid):
        session = self.active_handraise_sessions.get(qid)
        if not session: 
            return {"error": "Quiz session not found or has already been completed."}
        
        quiz_collection = self.handraise_quiz_db[SPECIFIC_RESPONSES_COLLECTION_NAME]
        quiz_doc = quiz_collection.find_one({"quiz_id": qid})
        if not quiz_doc:
            return {"error": "Could not find quiz data in the database."}
        
        q_idx = session.state['current_question_index']
        q_id = q_idx + 1
        
        q_results = self._aggregate_question_results(quiz_doc, q_id)
        quiz_collection.update_one(
            {"quiz_id": qid, "questions.question_id": q_id},
            {"$set": {"questions.$.results": q_results}}
        )
        
        summary_for_response = self._format_results_for_old_api(q_results, quiz_doc['questions'][q_idx])

        session.state['current_question_index'] += 1
        if session.state['current_question_index'] >= len(session.state['questions']):
            final_quiz_doc = quiz_collection.find_one({"quiz_id": qid})
            summary = self._finalize_and_save_quiz_summary(final_quiz_doc)
            session.stop_processing()
            del self.active_handraise_sessions[qid]
            logger.info(f"Quiz {qid} finalized, saved to DB, and in-memory session cleared.")
            return {'overall_summary': summary, 'summary_of_last_question': summary_for_response}
        
        session.state['responded_this_q'] = set()
        return {**self.get_current_question(qid), 'summary_of_last_question': summary_for_response}

    def _aggregate_question_results(self, quiz_doc, q_id):
        responses_for_q = []
        for p in quiz_doc.get('participants', []):
            for ans in p.get('answers', []):
                if ans.get('question_id') == q_id:
                    responses_for_q.append({'participant': p, 'answer': ans})
        
        if not responses_for_q:
            return {"total_responses": 0, "percentage_correct": 0, "first_responses": {}, "responses_by_option": {}}

        question_info = quiz_doc['questions'][q_id - 1]
        all_option_keys = [opt['key'] for opt in question_info['options']]
        responses_by_opt = {key: [] for key in all_option_keys}
        
        for resp in responses_for_q:
            opt_key = resp['answer']['option_chosen']
            if opt_key in responses_by_opt:
                responses_by_opt[opt_key].append(resp['participant'])

        total_responses = len(responses_for_q)
        correct_responses = len(responses_by_opt.get(question_info['correct_answer_key'], []))

        first_responses = {}
        for key in all_option_keys:
            responses_for_this_option = sorted([r for r in responses_for_q if r['answer']['option_chosen'] == key], key=lambda x: x['answer']['timestamp'])
            if responses_for_this_option:
                first = responses_for_this_option[0]
                full_name = f"{first['participant'].get('first_name', '')} {first['participant'].get('last_name', '')}".strip()
                first_responses[key] = {**first['answer'], "student_name": full_name}
        
        return {
            "total_responses": total_responses, "percentage_correct": self.calculate_percentage(correct_responses, total_responses),
            "first_responses": first_responses, "responses_by_option": responses_by_opt
        }

    def _format_results_for_old_api(self, q_results, q_info):
        responses_by_option_formatted = {
            k: [{'student_name': f"{s.get('first_name', '')} {s.get('last_name', '')}".strip()} for s in v]
            for k, v in q_results.get('responses_by_option', {}).items()
        }
        return {
            'question_number': q_info['question_id'], 'question': q_info['text'], 'options': [f"{opt['key'].upper()}) {opt['value']}" for opt in q_info['options']], 
            'responses_by_option': responses_by_option_formatted, 'percentage_correct': round(q_results.get('percentage_correct', 0), 2), 
            'percentage_wrong': round(100 - q_results.get('percentage_correct', 0), 2), 'correct_answer': q_info['correct_answer_key'], 'status': 'completed', 
            'first_raised': {k: (f"{v['student_name']} ({v['response_time_seconds']:.2f}s)" if v else 'N/A') for k, v in q_results.get('first_responses', {}).items()}
        }

    def _finalize_and_save_quiz_summary(self, final_quiz_doc):
        qid = final_quiz_doc['quiz_id']
        logger.info(f"[QuizAgent] Finalizing results for quiz {qid}.")
        total_questions = len(final_quiz_doc.get('questions', []))
        
        updated_participants = []
        for p in final_quiz_doc.get('participants', []):
            answers = p.get('answers', [])
            correct_count = sum(1 for a in answers if a.get('is_correct'))
            total_answered = len(answers)
            avg_time = sum(a['response_time_seconds'] for a in answers) / total_answered if total_answered > 0 else 0
            p['summary'] = {"score": correct_count, "correct_responses": correct_count, "accuracy_percentage": self.calculate_percentage(correct_count, total_answered), "avg_response_time_seconds": round(avg_time, 2)}
            updated_participants.append(p)

        self.handraise_quiz_db[SPECIFIC_RESPONSES_COLLECTION_NAME].update_one(
            {"quiz_id": qid},
            {"$set": {
                "participants": updated_participants,
                "status": "completed",
                "completed_at": datetime.utcnow()
            }}
        )
        logger.info(f"[QuizAgent] Marked quiz {qid} as 'completed' in MongoDB.")
        
        mongo_object_id_str = str(final_quiz_doc['_id'])
        first_student_event_id = None
        for p in updated_participants:
            summary = p['summary']
            total_answered = len(p['answers'])
            payload_data = {
                "correct_answers": summary['correct_responses'], "total_questions": total_questions,
                "score_percentage": self.calculate_percentage(summary['correct_responses'], total_questions),
                "unattempt_count": total_questions - total_answered,
                "incorrect_answers": total_answered - summary['correct_responses']
            }
            pg_result = store_quiz_event_to_postgres(
                quiz_id=qid, user_id=p['user_id'], event_type="AI_TUTOR_QUIZ", subject=final_quiz_doc['subject'], 
                topic=final_quiz_doc['topic'], sub_topic=final_quiz_doc['sub_topic'], payload_data=payload_data, 
                parent_event_id=(None if first_student_event_id is None else first_student_event_id), 
                mongo_object_id=mongo_object_id_str, status='done'
            )
            if first_student_event_id is None and pg_result.get("success"):
                first_student_event_id = pg_result.get("event_id")

        return {'quiz_id': qid, 'message': 'Quiz completed & results finalized.', 'dashboard_url': f'/content/engagement_dashboard?quiz_id={qid}', 'center_code': final_quiz_doc.get('center_code'), 'process_selector_id': final_quiz_doc.get('process_selector_id'), 'topic': final_quiz_doc.get('topic'), 'sub_topic': final_quiz_doc.get('sub_topic')}
    
    def calculate_percentage(self, num, den):
        return round((num / den * 100), 2) if den > 0 else 0.0

    def start_simple_quiz(self, teaching_plan, process_selector_id, sub_topic, topic, student_id, subject):
        try:
            student_details = fetch_student_details_from_postgres(student_id)
            if not student_details:
                return {"error": f"Student with ID {student_id} not found."}
            
            sessions_collection = self.student_quiz_db[STUDENT_QUIZ_SESSIONS_COLLECTION_NAME]
            # CHANGED: Use 'incomplete' instead of 'abandoned'
            previous = sessions_collection.update_many(
                {"user_id": student_id, "process_selector_id": process_selector_id, "status": "active"},
                {"$set": {"status": "incomplete", "completed_at": datetime.utcnow()}}
            )
            if previous.modified_count > 0:
                logger.warning(f"Marked {previous.modified_count} previous active student quizzes as incomplete for user {student_id}.")

            existing_questions = self._fetch_existing_questions(process_selector_id)
            questions = self.generate_questions(teaching_plan, existing_questions, subject)
            quiz_id = str(uuid.uuid4())
            
            session_data = {
                "quiz_id": quiz_id, "user_id": student_id, "process_selector_id": process_selector_id,
                "sub_topic": sub_topic, "topic": topic, "subject": subject, 
                "questions": questions, "answers": [], "score": 0, "current_question_index": 0, 
                "status": "active", "created_at": datetime.utcnow(),
                **{k: v for k, v in student_details.items() if k != 'id'}
            }
            if isinstance(session_data.get('dob'), date):
                session_data['dob'] = session_data['dob'].isoformat()
            
            sessions_collection.insert_one(session_data)
            logger.info(f"Created 'active' student panel quiz session in DB for quiz_id {quiz_id}")
            
            q1 = questions[0]
            return {"quiz_id": quiz_id, "question_number": 1, "total_questions": len(questions), "question": q1['question'], "options": q1['options'], "status": "active"}
        except Exception as e:
            logger.error(f"[QuizAgent] Error starting simple quiz: {e}", exc_info=True)
            return {"error": "An unexpected error occurred."}
    
    def submit_answer_and_get_next(self, quiz_id, user_answer):
        try:
            sessions = self.student_quiz_db[STUDENT_QUIZ_SESSIONS_COLLECTION_NAME]
            session = sessions.find_one({"quiz_id": quiz_id, "status": "active"})
            if not session: return {"error": "Quiz not found or is no longer active."}
            
            q_idx = session['current_question_index']
            question = session['questions'][q_idx]
            is_correct = user_answer.lower() == question['correct'].lower()
            answer_doc = {"question_number": q_idx + 1, "user_answer": user_answer.upper(), "correct_answer": question['correct'].upper(), "is_correct": is_correct}
            
            current_answers = session.get('answers', []) + [answer_doc]
            current_correct_count = sum(1 for ans in current_answers if ans['is_correct'])
            total_questions = len(session['questions'])
            
            next_q_idx = q_idx + 1

            if next_q_idx >= total_questions:
                final_score_percentage = self.calculate_percentage(current_correct_count, total_questions)
                
                sessions.update_one(
                    {"_id": session['_id']},
                    {"$set": {
                        "answers": current_answers, "score": final_score_percentage,
                        "current_question_index": next_q_idx, "status": "completed",
                        "completed_at": datetime.utcnow()
                    }}
                )

                final_pg_payload = {
                    "correct_answers": current_correct_count,
                    "total_questions": total_questions,
                    "score_percentage": final_score_percentage,
                    "incorrect_answers": total_questions - current_correct_count
                }
                store_quiz_event_to_postgres(
                    quiz_id, session['user_id'], "STUDENT_PANEL_QUIZ", 
                    session['subject'], session['topic'], session['sub_topic'], 
                    final_pg_payload, mongo_object_id=str(session['_id']), status='done'
                )
                
                return {"result": "correct" if is_correct else "incorrect", "correct_answer": question['correct'].upper(), "quiz_completed": True, "final_score": final_score_percentage, "total_questions": total_questions}
            else:
                score_percentage = self.calculate_percentage(current_correct_count, next_q_idx)
                sessions.update_one(
                    {"_id": session['_id']},
                    {"$set": {
                        "answers": current_answers, "score": score_percentage,
                        "current_question_index": next_q_idx
                    }}
                )
                next_q = session['questions'][next_q_idx]
                return {"result": "correct" if is_correct else "incorrect", "correct_answer": question['correct'].upper(), "next_question": {"quiz_id": quiz_id, "question_number": next_q_idx + 1, "total_questions": len(session['questions']), "question": next_q['question'], "options": next_q['options']}}
        except Exception as e:
            logger.error(f"Error submitting answer: {e}", exc_info=True)
            return {"error": "An unexpected error occurred."}

class GenerateQnAAgent:
    def __init__(self, quiz_agent_inst):
        self.quiz_agent = quiz_agent_inst

    def student_engagement_dashboard_endpoint(self, quiz_id: str, student_id: str = None):
        from flask import jsonify
        db = self.quiz_agent.student_quiz_db
        session = db[STUDENT_QUIZ_SESSIONS_COLLECTION_NAME].find_one({"quiz_id": quiz_id})
        if not session: 
            return jsonify({"error": "Quiz session not found"}), 404
        
        for key, value in session.items():
            if isinstance(value, ObjectId): session[key] = str(value)
            elif isinstance(value, (datetime, date)): session[key] = value.isoformat()

        return jsonify(session), 200

    def next_question_endpoint(self, quiz_id: str, data: dict):
        from flask import jsonify
        try:
            if 'user_answer' in data:
                answer = data.get('user_answer')
                if not answer or not isinstance(answer, str):
                    return jsonify({"error": "user_answer must be provided as a string"}), 400
                return jsonify(self.quiz_agent.submit_answer_and_get_next(quiz_id, answer)), 200
            else:
                return jsonify(self.quiz_agent.next_question(quiz_id)), 200
        except Exception as e:
            logger.error(f"[GenerateQnAAgent] Error in next_question_endpoint: {e}", exc_info=True)
            return jsonify({'error': "Internal server error"}), 500

    def engagement_dashboard_endpoint(self, qid):
        from flask import jsonify
        logger.info(f"[GenerateQnAAgent] Request for hand-raise quiz dashboard. quiz_id: {qid}")
        try:
            quiz_doc = self.quiz_agent.handraise_quiz_db[SPECIFIC_RESPONSES_COLLECTION_NAME].find_one({'quiz_id': str(qid)})
            if not quiz_doc:
                return jsonify({"error": f"No quiz data found for quiz ID: {qid}"}), 404
            
            # CHANGED: Use 'incomplete' instead of 'abandoned'
            if quiz_doc.get('status') == 'incomplete':
                return jsonify({"message": f"Quiz was left incomplete. No final results to show.", "quiz_id": qid, "status": "incomplete"}), 200

            if quiz_doc.get('status') != 'completed':
                 return jsonify({"error": f"Quiz {qid} is still active or in an unknown state."}), 400

            logger.info(f"[GenerateQnAAgent] Found completed quiz doc. Aggregating data for dashboard.")
            participants = quiz_doc.get('participants', [])
            s_labs = [f"{p.get('first_name', '')} {p.get('last_name', 'Unk')}".strip() for p in participants]
            frqs = [len(p.get('answers', [])) for p in participants]
            
            s_ranks = []
            for p in participants:
                summary = p.get('summary', {})
                acc_p = summary.get('accuracy_percentage', 0.0)
                perf_msg = ("Excellent!" if acc_p >= 90 else "Great job!" if acc_p >= 75 else "Good effort." if acc_p >= 60 else "Fair job!" if acc_p >= 40 else "Needs improvement.")
                student_name = f"{p.get('first_name', '')} {p.get('last_name', 'Unk')}".strip()
                s_ranks.append({'student_name': student_name, 'score': summary.get('score', 0), 'avg_response_time_seconds': summary.get('avg_response_time_seconds'), 'accuracy_percentage': acc_p, 'performance_message': perf_msg})

            s_ranks = sorted(s_ranks, key=lambda x: (x.get('score', 0), -(x.get('avg_response_time_seconds', float('inf')))), reverse=True)
            for i, r in enumerate(s_ranks): r['rank'] = i + 1
            
            total_participations = sum(frqs)
            total_correct_answers = sum(p.get('summary', {}).get('correct_responses', 0) for p in participants)
            overall_accuracy = self.quiz_agent.calculate_percentage(total_correct_answers, total_participations)
            avg_response_time_overall = (sum(p.get('summary', {}).get('avg_response_time_seconds', 0) * len(p.get('answers',[])) for p in participants) / total_participations) if total_participations > 0 else 0
            
            q_sums = []
            for q_doc in quiz_doc.get('questions', []):
                q_res = q_doc.get('results')
                if not q_res: continue
                def fmt_fr(fr_info):
                    if not fr_info: return 'N/A'
                    return f"{fr_info.get('student_name', 'N/A')} ({fr_info.get('response_time_seconds', 0):.2f}s)"

                q_sums.append({'question_number': q_doc.get('question_id'), 'question': q_doc.get('text'), 'options': [f"{opt['key'].upper()}) {opt['value']}" for opt in q_doc.get('options', [])], 'correct_answer': q_doc.get('correct_answer_key', '').upper(), 'first_raised': {k: fmt_fr(v) for k, v in q_res.get('first_responses', {}).items()}, 'percentage_correct': round(q_res.get('percentage_correct', 0), 2), 'percentage_wrong': round(100 - q_res.get('percentage_correct', 0), 2)})

            response_data = {'quiz_id': qid, 'center_code': quiz_doc.get('center_code', 'N/A'), 'total_answers_recorded': total_participations, 'overall_accuracy': overall_accuracy, 'avg_response_time': round(avg_response_time_overall, 2), 'active_students': len(s_labs), 'leaderboard': s_ranks[:10], 'question_summaries': q_sums}
            logger.info(f"[GenerateQnAAgent] Successfully generated dashboard for quiz {qid}.")
            return jsonify(response_data), 200
        except Exception as e:
            logger.error(f"[GenerateQnAAgent] Error generating dashboard: {e}", exc_info=True)
            return jsonify({"error": "Failed to generate dashboard", "details": str(e)}), 500
