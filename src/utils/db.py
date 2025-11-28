import logging
import os
import sys
import uuid
import json
from datetime import datetime
import psycopg2
from bson import ObjectId
from psycopg2 import extras
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError, OperationFailure

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import (
    POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_HOST, POSTGRES_PORT,
    SCHEMA, MONGODB_URI, HANDRAISE_DB_NAME, STUDENTPANEL_DB_NAME
)


logger = logging.getLogger(__name__)


def get_postgres_connection():
    """
    Establishes and returns a PostgreSQL connection.
    """
    try:
        logger.debug("[DB] Attempting to connect to PostgreSQL...")
        pg_conn_params = {
            "dbname": POSTGRES_DB, 
            "user": POSTGRES_USER,
            "password": POSTGRES_PASSWORD, 
            "host": POSTGRES_HOST, 
            "port": POSTGRES_PORT
        }
        conn = psycopg2.connect(**pg_conn_params)
        logger.debug("[DB] Successfully connected to PostgreSQL server.")
        return conn
    except psycopg2.Error as e:
        logger.error(f"[DB] PostgreSQL connection error: {e}", exc_info=True)
        raise

def fetch_student_details_from_postgres(student_id: str):
    """
    MODIFIED: Fetches first_name, last_name, and other details for a specific student.
    """
    conn = None
    logger.debug(f"[DB] Fetching student details from PostgreSQL for student_id: {student_id}")
    try:
        conn = get_postgres_connection()
        cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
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
                student_email
            FROM {SCHEMA}.students WHERE id = %s;
        """
        cur.execute(query, (student_id,))
        result = cur.fetchone()
        
        if result:
            logger.info(f"[DB] Found student details for {student_id}.")
            return dict(result)
        else:
            logger.warning(f"[DB] No student details found in PostgreSQL for student_id: {student_id}")
            return None
    except psycopg2.Error as e:
        logger.error(f"[DB] PostgreSQL error while fetching student details: {e}", exc_info=True)
        return None
    finally:
        if conn:
            cur.close()
            conn.close()
            logger.debug("[DB] PostgreSQL connection closed.")

def fetch_topic_details_from_postgres(process_selector_id: str):
    """
    Fetches topic, sub_topic, and subject from the PostgreSQL database.
    """
    conn = None
    logger.debug(f"[DB] Fetching topic details from PostgreSQL for process_selector_id: {process_selector_id}")
    try:
        conn = get_postgres_connection()
        cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)

        schema = SCHEMA
        query = f"""
            SELECT sub_topic_name as sub_topic, topic_name as topic, subject_name as subject, process_selector_id
            FROM {schema}.process_selector_mapping 
            WHERE process_selector_id = %s;
        """
        
        logger.debug(f"[DB] Executing query: {cur.mogrify(query, (process_selector_id,)).decode('utf-8')}")
        cur.execute(query, (process_selector_id,))
        result = cur.fetchone()
        
        if result:
            logger.info(f"[DB] Found topic details for {process_selector_id}.")
            return dict(result)
        else:
            logger.warning(f"[DB] No topic details found in PostgreSQL for process_selector_id: {process_selector_id}")
            return None

    except psycopg2.Error as e:
        logger.error(f"[DB] PostgreSQL error while fetching topic details: {e}", exc_info=True)
        return None
    finally:
        if conn:
            cur.close()
            conn.close()
            logger.debug("[DB] PostgreSQL connection closed.")

def get_mongo_client():
    """
    Establishes and returns a MongoDB client connection.
    """
    try:
        logger.debug("[DB] Attempting to connect to MongoDB...")
        mongo_uri = MONGODB_URI
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
        client.admin.command('ping')
        logger.debug("[DB] Successfully connected to MongoDB server.")
        return client
    except (ConnectionFailure, ServerSelectionTimeoutError) as e:
        logger.error(f"[DB] MongoDB connection error: {str(e)}. Check URI and server status.", exc_info=True)
        raise


def get_teaching_plan_from_mongo(process_selector_id: str, subject: str, quiz_type: str):
    """
    Fetches teaching plan content from the correct MongoDB database and collection
    based on the quiz type and subject.
    """
    client = None
    logger.debug(f"[DB] Fetching teaching plan from MongoDB for process_selector_id: {process_selector_id}, subject: {subject}, type: {quiz_type}")
    
    if not subject or not isinstance(subject, str) or not subject.strip():
        logger.error(f"[DB] Invalid or missing subject for teaching plan fetch: {subject}")
        from flask import jsonify
        return None, None, (jsonify({"error": "Internal error: subject is required to find teaching content"}), 500)

    try:
        if quiz_type == 'handraise':
            db_name = HANDRAISE_DB_NAME
            collection_name = f"{subject.lower()}_classroom"
        elif quiz_type == 'normal':
            db_name = STUDENTPANEL_DB_NAME
            collection_name = f"{subject.lower()}_studentpanel"
        else:
            logger.error(f"[DB] Invalid quiz_type provided: {quiz_type}")
            from flask import jsonify
            return None, None, (jsonify({"error": f"Invalid quiz type specified: {quiz_type}"}), 400)
            
        client = get_mongo_client()
        db = client[db_name]
        
        collection = db[collection_name]
        logger.debug(f"[DB] Querying database '{db_name}', collection '{collection_name}' for process_selector_id: {process_selector_id}")
        document = collection.find_one({"process_selector_id": process_selector_id})
        
        if not document:
            from flask import jsonify
            logger.warning(f"[DB] No teaching content document found in {db_name}.{collection_name} for process_selector_id: {process_selector_id}")
            return None, None, (jsonify({"error": "No teaching content found for the provided process_selector_id"}), 404)
        
        logger.info(f"[DB] Found teaching content document for {process_selector_id}.")
        content_parts = [str(document.get(key, "")) for key in sorted(document.keys()) if key.startswith("slide") and document.get(key)]
        if greeting := document.get("greeting"): content_parts.insert(0, str(greeting))
        if summary := document.get("final_summary"): content_parts.append(str(summary))
        
        teaching_plan = "\n\n".join(content_parts)
        narration_id = document.get("narration_id", "")
        
        logger.info(f"[DB] Assembled teaching plan (length: {len(teaching_plan)}) from {db_name}.{collection_name}.")
        return teaching_plan, narration_id, None
        
    except Exception as e:
        from flask import jsonify
        logger.error(f"[DB] Error fetching teaching plan from MongoDB: {e}", exc_info=True)
        return None, None, (jsonify({"error": "Failed to fetch teaching content"}), 500)
    finally:
        if client:
            client.close()
            logger.debug("[DB] MongoDB connection closed.")

def store_quiz_event_to_postgres(quiz_id: str, user_id: str, event_type: str, subject: str, topic: str, sub_topic: str, payload_data: dict, parent_event_id: int = None, mongo_object_id: str = None, status: str = 'new'):
    """
    MODIFIED: Stores a quiz-related event in the PostgreSQL `raw_events` table.
    Now takes a 'status' parameter to set the final status directly upon creation.
    """
    conn = None
    logger.debug(f"[DB] Storing event to PostgreSQL. user_id: {user_id}, type: {event_type}, status: {status}")
    try:
        conn = get_postgres_connection()
        cur = conn.cursor()
        
        is_first_event_of_group = parent_event_id is None
        
        insert_query = f"""
            INSERT INTO {SCHEMA}.raw_events 
            (user_id, parent_event_id, event_type, subject_name, topic_name, sub_topic_name, payload, status, created_at, mongo_object_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id;
        """
        
        payload_json = json.dumps(payload_data)
        created_at = datetime.utcnow()
        
        cur.execute(insert_query, (
            user_id, parent_event_id, event_type, subject, topic, sub_topic,
            payload_json, status, created_at, mongo_object_id
        ))
        
        event_id = cur.fetchone()[0]
        
        if is_first_event_of_group:
            logger.debug(f"[DB] First event of group (id: {event_id}). Setting parent_event_id to self.")
            update_query = f"UPDATE {SCHEMA}.raw_events SET parent_event_id = %s WHERE id = %s;"
            cur.execute(update_query, (event_id, event_id))
            parent_event_id = event_id
        
        conn.commit()
        
        logger.info(f"Successfully stored event to PostgreSQL: event_id={event_id}, user_id={user_id}, parent_id={parent_event_id}, type={event_type}")
        return {"success": True, "event_id": event_id, "user_id": user_id} 
        
    except psycopg2.Error as e:
        if conn: conn.rollback()
        logger.error(f"[DB] PostgreSQL error while storing quiz event: {e}", exc_info=True)
        return {"success": False, "error": f"PostgreSQL error: {str(e)}"}
    except Exception as e:
        if conn: conn.rollback()
        logger.error(f"[DB] Unexpected error while storing quiz event: {e}", exc_info=True)
        return {"success": False, "error": f"Unexpected error: {str(e)}"}
    finally:
        if conn:
            cur.close()
            conn.close()
            logger.debug("[DB] PostgreSQL connection closed.")

# The update_student_quiz_payload_in_postgres function is no longer required and has been removed.
