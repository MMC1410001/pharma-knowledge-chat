# main.py - FastAPI Backend for Pharma Chatbot with Natural Language Response
import os
import json
import re
from warnings import filters
import openai
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from typing import Dict, List, Optional, Any
from dotenv import load_dotenv
# from sentence_transformers import SentenceTransformer
import uvicorn
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Optional, Literal, Dict
import google.generativeai as genai
import logging
from fastapi.responses import StreamingResponse


load_dotenv()

logging.basicConfig(
    level=logging.INFO,  
    format="%(asctime)s - %(levelname)s - %(message)s"
)

class PharmaChatbot:
    def __init__(self):
        """Initialize the Pharma Chatbot"""
        # Initialize OpenAI

        openai.api_key = os.getenv("OPENAI_API_KEY")
        if not openai.api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        
        
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        

        self.qdrant_client = QdrantClient(
        url="http://203.0.113.10:6333",
        timeout=50.0  
        )

        # self.collection_name = "Pharma-1"
        self.collection_name = "inference"

        # self.vector_dimension = 1536
        self.vector_dimension = 768

        self.conversation_history = {}  # Holds chat turns for each session
        self.max_history_turns = 5

        logging.info("Pharma Chatbot initialized with deployed Qdrant!")

        


    def detect_intent(self, user_query: str) -> str:
        """
        Detect user intent using GPT-4
        
        Args:
            user_query: The user's input query
            
        Returns:
            Intent as string: either "semantic_search" or "filter"
        """
        prompt = f"""You are an intent classifier for a pharmaceutical database chatbot.

    Given a user query, classify it into one of these intents:

    1. "semantic_search" - For queries asking for general information, performance, usage, effects, descriptions about medicines
    2. "filter" - For queries asking to find/list medicines based on specific themes, categories, region or theme reasons

    SEMANTIC SEARCH Examples (use when user wants to LEARN ABOUT or UNDERSTAND):
    - "How is Ospaan D performing?" → semantic_search
    Reason: User wants to understand performance information about a specific medicine
    - "What is Paracetamol used for?" → semantic_search  
    Reason: User wants to learn about usage/indications of a medicine
    - "Tell me about Aspirin side effects" → semantic_search
    Reason: User wants descriptive information about side effects
    - "How effective is Virilix?" → semantic_search
    Reason: User wants to understand effectiveness information
    - "What are the benefits of Ibuprofen?" → semantic_search
    Reason: User seeks descriptive information about benefits
    - "Explain the safety profile of Ospaan D" → semantic_search
    Reason: User wants detailed explanation about safety information
    - "What is the market performance of medicine X?" → semantic_search
    Reason: User wants to understand specific performance data

    FILTER Examples (use when user wants to FIND or LIST medicines):
    - "Give me the product efficacy based information on Ospaan D" → filter
    Reason: User wants to retrieve structured data/themes about efficacy
    - "List medicines with high efficacy" → filter
    Reason: User wants to find multiple medicines matching efficacy criteria
    - "Show me medicines with safety concerns" → filter
    Reason: User wants to filter medicines by safety theme/category
    - "Find medicines based on product performance" → filter
    Reason: User wants to search medicines using performance as filter criteria
    - "Which medicines are available in Mumbai?" → filter
    Reason: User wants to filter medicines by region
    - "Show all medicines in the Product Efficacy category" → filter
    Reason: User wants to filter by specific theme category
    - "Find medicines with theme reason containing 'fast action'" → filter
    Reason: User wants to filter by specific theme reasons
    - "Product performance and safety concerns for Virilix and Ospaan D" → filter
    Reason: User wants structured data for multiple medicines with specific criteria
    - "Give me all Safety Profile related information" → filter
    Reason: User wants to retrieve all items matching safety profile theme

    Key Decision Rules:
    - If query asks "What/How/Why/Explain/Tell me about" a specific medicine → semantic_search
    - If query asks "List/Show/Find/Give me medicines/Give me information" with criteria → filter  
    - If query seeks understanding/explanation of medicine properties → semantic_search
    - If query seeks to discover/retrieve multiple items or structured data → filter
    - If query mentions specific themes like "Product Efficacy", "Safety Profile", "Market Performance" → filter
    - If query asks for information "based on" criteria → filter

    User Query: "{user_query}"

    Respond with only one word: either "semantic_search" or "filter"
    """
        
        try:
            response = openai.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0
            )
            
            intent = response.choices[0].message.content.strip().lower()
            
            # Validate intent
            if intent not in ["semantic_search", "filter"]:
                intent = "semantic_search"
                logging.warning(f"⚠️ Invalid intent detected: {intent}. Defaulting to semantic_search")
                return "semantic_search"
                intent = "semantic_search"
                
            logging.info(f"🎯 Intent detected: {intent}")
            return intent
            
        except Exception as e:
            print(f"❌ Error in intent detection: {e}")
            return "semantic_search"  # Default fallback

#  # -----------------------X--------------------------------X---------------------------------------------   
    def classify_meta_or_task_query(self, user_query: str) -> str:
        """
        Classifies the query as either 'meta_query' or 'task_query'.
        """
        prompt = f"""
    Classify this query as:
    - "meta_query" → if it's a greeting, vague message, or casual small talk (e.g., "hi", "hello", "what's up?")
    - "task_query" → if it's a real question about medicines, doctor feedback, pharma insights, product performance, safety, etc.

    User query: "{user_query}"

    Only reply with one word: "meta_query" or "task_query".
    """
        try:
            response = openai.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5,
                temperature=0
            )
            tag = response.choices[0].message.content.strip().lower()
            return tag if tag in ["meta_query", "task_query"] else "task_query"
        except Exception as e:
            logging.error(f" Meta query classification failed: {e}")
            return "meta_query"
        
    def generate_closing_response(self, user_query: str) -> str:
        """
        Use LLM to generate a polite conversation ending message.
        """
        prompt = f"""
    The user said: "{user_query}"

    Generate a warm, polite closing message (under 30 words) as a pharma insights assistant.
    Keep it respectful and helpful — no need to follow up.

    Examples:
    - You're welcome! Let me know if you need anything else. Take care!
    - Glad I could help. Feel free to reach out again. Bye!
    - You're all set. Talk to you soon!

    Only return a short polite message.
    """

        try:
            response = openai.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=60,
                temperature=0.4
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logging.error(f"❌ LLM closing message generation failed: {e}")
            return "🙏 You’re welcome! Let me know if you need more pharma insights. Take care!"


# # -----------------------X--------------------------------X----------------------------------------------

        
    def generate_greeting_response(self, user_query: str) -> str:
        """
        Uses LLM to generate a friendly response when the user sends a greeting like 'hi', 'hello', etc.
        """
        prompt = f"""
    You are a friendly assistant for a pharmaceutical insights chatbot.

    The user just greeted you by saying: "{user_query}"

    Respond with a polite, professional greeting (under 40 words) that encourages the user to ask something pharma-related.

    Example responses:
    - "Hello! I can help with insights into medicine performance and doctor feedback. Feel free to ask a question!"
    - "Hi! Ask me about a medicine, region, or pharma concern, and I’ll find relevant insights."

    Only generate one natural, helpful response.
    """

        try:
            response = openai.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=80,
                temperature=0.5
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logging.error(f"❌ LLM greeting generation failed: {e}")
            return "👋 Hello! I’m here to help with pharmaceutical insights. Try asking about a medicine’s performance or doctor feedback."
        
    def detect_closure_intent_llm(self, user_query: str) -> bool:
        """
        Uses GPT to determine whether the query is a polite closing (e.g., thank you, bye).
        """
        prompt = f"""
    Classify the following user message as either:

    - "closure" → if the user is ending the conversation (e.g., "thank you", "bye", "that's all", "appreciate it", "done for now")
    - "not_closure" → if the user is asking something or continuing the conversation

    User message: "{user_query}"

    Respond with only one word: "closure" or "not_closure"
    """

        try:
            response = openai.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5,
                temperature=0
            )
            tag = response.choices[0].message.content.strip().lower()
            return tag == "closure"
        except Exception as e:
            logging.error(f"LLM closure intent detection failed: {e}")
            return False



#  # -----------------------X--------------------------------X---------------------------------------------   

        
    def extract_filters_with_llm(self, user_query: str) -> Dict[str, str]:
        """
        Extract filter criteria from user query using GPT-4
        
        Args:
            user_query: The user's input query
            
        Returns:
            Dictionary with filter criteria
        """
        prompt = f"""
Extract filter criteria from the user query for a pharmaceutical database.

The database has these fields:
- product
- theme: Categories like "Product Efficacy", "Safety Profile", "Market Performance", etc.
- insight: Detailed reasons/descriptions related to the theme
- region: City or region (e.g., Mumbai, Navi Mumbai, Delhi, etc.)


Given the user query, extract the relevant filter criteria and return a JSON object.
If no specific criteria is mentioned, return an empty JSON object {{}}.

Examples:
- "Give me the product efficacy based information" → {{"theme": "Product Efficacy"}}
- "Show me medicines with safety concerns" → {{"theme": "Safety Profile"}}
- "Find medicines with high performance ratings" → {{"theme": "Market Performance"}}
- "List medicines where tablets were appreciated for fast action" → {{"insight": "fast action"}}
- "Product performance and safety concerns for Virilix and Ospaan D"  → {{"product": ["Virilix", "Ospaan D"], "theme": "Product Performance", "insight": "safety concerns"}}
- "Talk to me about the medicines from Navi Mumbai" → {{"region": "Navi Mumbai"}}

  
Important: 
- Only include fields that are clearly mentioned in the query
- Use exact matching terms when possible
- If unsure, return empty object {{}}

User Query: "{user_query}"

Return only a valid JSON object:
"""

        try:
            response = openai.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=150,
                temperature=0
            )
            
            filter_text = response.choices[0].message.content.strip()
            filter_text = re.sub(r"```json|```", "", filter_text).strip()
            
            # Try to parse the JSON response
            try:
                filters = json.loads(filter_text)
                logging.info(f"🧪 Extracted filters: {filters}")
                return filters
            except json.JSONDecodeError:
                logging.warning(f" Failed to parse filter JSON: {filter_text}")
                return {}
                
        except Exception as e:
            print(f"❌ Error in filter extraction: {e}")
            return {}
    
    # def get_embedding(self, text: str) -> List[float]:
    #     """
    #     Get text embedding using OpenAI's text-embedding-ada-002
        
    #     Args:
    #         text: Text to embed
            
    #     Returns:
    #         List of embedding values
    #     """
    #     # try:
    #     #     response = openai.embeddings.create(
    #     #         # model="text-embedding-ada-002",
    #     #         model="text-embedding-3-small",
    #     #         input=text,
                
    #     #     )
    #     try:
    #         model = SentenceTransformer(
    #             "jinaai/jina-embeddings-v2-base-en", # switch to en/zh for English or Chinese
    #             trust_remote_code=True
    #         )
    #         return model.encode(text).tolist()
    #     except Exception as e:
    #         print(f"Error getting embedding: {str(e)}")
    #         return []
    def get_embedding(self, text: str, mode: str = "query") -> List[float]:
        """
        Generate embeddings using Gemini's embedding-001 model.

        Args:
            text (str): The input text to embed.
            mode (str): 'query' or 'document' based on use case.

        Returns:
            List[float]: 768-dimensional embedding vector.
        """
        try:
            task = "RETRIEVAL_QUERY" if mode == "query" else "RETRIEVAL_DOCUMENT"
            response = genai.embed_content(
                model="models/embedding-001",
                content=text,
                task_type=task
            )
            return response["embedding"]
        except Exception as e:
            logging.error(f" Gemini embedding error: {e}")

            return []

    
    def semantic_search(self, user_query: str, limit: int = 30) -> List[Dict[str, Any]]:
        """
        Perform semantic search using vector similarity
        
        Args:
            user_query: The user's query
            limit: Maximum number of results to return
            
        Returns:
            List of search results
        """
        try:
            # Get embedding for the query
            query_vector = self.get_embedding(user_query)
            if not query_vector:
                return []
            
            # Perform vector search
            search_results = self.qdrant_client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=limit,
                with_payload=True,
                with_vectors=False
            )
            
            results = []
            for hit in search_results:
                product_value = hit.payload.get('product', '')
                logging.info(f"🔍 Processing hit - Product: '{product_value}' (type: {type(product_value)})")
                
                result_dict = {
                    'id': hit.id,
                    'score': hit.score,
                    'product': product_value,
                    'theme': hit.payload.get('theme', ''),
                    'insight': hit.payload.get('insight', ''),
                    'region': hit.payload.get('region', ''),
                    'payload': hit.payload
                }
                results.append(result_dict)
                
                # Log the first few results in detail
                if len(results) <= 3:
                    logging.info(f"🔍 Result {len(results)}: {result_dict}")
            
            logging.info(f" Found {len(results)} semantic search results")
            logging.info(f"🔍 First result product: {results[0]['product'] if results else 'No results'}")
            return results
            
        except Exception as e:
            logging.error(f" Error in semantic search: {e}")
            return []
    
    def filter_search(self, filters: Dict[str, str], limit: int = 50) -> List[Dict[str, Any]]:
        """
        Perform filtered search using Qdrant payload filtering
        
        Args:
            filters: Dictionary containing filter criteria
            limit: Maximum number of results to return
            
        Returns:
            List of filtered results
        """
       

        try:
            if not filters:
                logging.warning("No filters provided")
                return []

            # First try: semantic filter search (only region, product, theme used as structured filters)
            query_text = filters.get("theme") or filters.get("insight", "")
            results = self.semantic_filter_search(query_text, filters, limit=limit)

            #Fallback: if semantic-filter search yields nothing, do plain semantic search
            if not results:
                logging.info("No results found in semantic filter search — falling back to semantic search")
                # fallback_query = filters.get("insight") or filters.get("theme") or "pharma"
                # results = self.semantic_search(fallback_query)
                results = self.semantic_search(" ".join(f"{k}: {v}" for k, v in filters.items()) or "pharma")


            return results

        except Exception as e:
            logging.error(f"Error in filter search: {e}")
            return []




    
    def semantic_filter_search(self, text: str, filters: Dict[str, str], limit: int = 50) -> List[Dict[str, Any]]:
        """
        Perform semantic vector search using a theme or insight embedding,
        combined with structured payload filters like region or product.
        """
        try:
            embedding = self.get_embedding(text)
            if not embedding:
                return []

            # Structured filters (region, product)
            must_conditions = []


            for key in ["region", "product", "theme"]:
                if key in filters:
                    values = filters[key]
                    if isinstance(values, str):
                        values = [values]
                    for value in values:
                        must_conditions.append(
                            FieldCondition(key=key, match=MatchValue(value=value))
                        )

            logging.info(f"Query vector search with structured filters: {[c.key for c in must_conditions]}")
            logging.debug(f"Incoming filters: {filters}")

            search_filter = Filter(must=must_conditions) if must_conditions else None

            search_results = self.qdrant_client.search(
                collection_name=self.collection_name,
                query_vector=embedding,
                limit=limit,
                with_payload=True,
                with_vectors=False,
                query_filter=search_filter
            )

            results = []
            for hit in search_results:
                results.append({
                    'id': hit.id,
                    'score': hit.score,
                    'product': hit.payload.get('product', ''),
                    'theme': hit.payload.get('theme', ''),
                    'insight': hit.payload.get('insight', ''),
                    'region': hit.payload.get('region', ''),
                    'payload': hit.payload
                })

            logging.info(f" Found {len(results)} semantic-filtered results for: {text}")
            return results

        except Exception as e:
            logging.error(f"Error in semantic_filter_search: {e}")
            return []

    def search_product_kb(self, product_name: str, query: str, top_k: int = 5):
        """
        Search the product_res KB for a given product.
        Returns KB blocks (points) if found.
        """
        try:
            # Normalize product name to lowercase for consistent matching
            normalized_product = product_name.lower().strip()
            logging.info(f"🔍 Searching KB for product: {product_name} (normalized: {normalized_product})")
            
            vector = self.get_embedding(query)
            if not vector:
                logging.warning(f"⚠️ Failed to generate embedding for query: {query}")
                return []
                
            logging.info(f"🔍 Searching collection 'product_res' with vector dimension: {len(vector)}")
            
            # First try: Exact product name match
            search_results = self.qdrant_client.search(
                collection_name="product_res",
                query_vector=vector,
                limit=top_k,
                with_payload=True,
                query_filter={
                    "must": [
                        {"key": "product", "match": {"value": normalized_product}}
                    ]
                }
            )
            
            # If no exact match, try case-insensitive partial matching
            if not search_results:
                logging.info(f"🔍 No exact match found, trying case-insensitive match...")
                
                # Get all products from product_res collection to find similar names
                all_products = self.qdrant_client.scroll(
                    collection_name="product_res",
                    limit=100,
                    with_payload=True,
                    with_vectors=False
                )[0]
                
                # Find products with similar names
                similar_products = []
                for point in all_products:
                    if hasattr(point, 'payload') and point.payload:
                        kb_product = point.payload.get('product', '').lower()
                        if (normalized_product in kb_product or 
                            kb_product in normalized_product or
                            self._similar_product_names(normalized_product, kb_product)):
                            similar_products.append(point)
                
                if similar_products:
                    logging.info(f"🔍 Found {len(similar_products)} similar products: {[p.payload.get('product', '') for p in similar_products]}")
                    # Use the most similar product for search
                    best_match = similar_products[0]
                    best_product = best_match.payload.get('product', '')
                    logging.info(f"🔍 Using best match: {best_product}")
                    
                    search_results = self.qdrant_client.search(
                        collection_name="product_res",
                        query_vector=vector,
                        limit=top_k,
                        with_payload=True,
                        query_filter={
                            "must": [
                                {"key": "product", "match": {"value": best_product}}
                            ]
                        }
                    )
                else:
                    logging.warning(f"⚠️ No similar products found for: {product_name}")
            
            logging.info(f"🔍 KB search returned {len(search_results)} results")
            return search_results
            
        except Exception as e:
            logging.error(f"❌ Error in search_product_kb: {e}")
            return []

    def _similar_product_names(self, name1: str, name2: str) -> bool:
        """
        Check if two product names are similar (handles common variations)
        """
        # Remove common suffixes and prefixes
        clean1 = name1.replace('-', '').replace(' ', '').lower()
        clean2 = name2.replace('-', '').replace(' ', '').lower()
        
        # Check for exact match after cleaning
        if clean1 == clean2:
            return True
        
        # Check if one contains the other (e.g., "acmecal" in "acmecal-d")
        if clean1 in clean2 or clean2 in clean1:
            return True
        
        # Check for common abbreviations
        if len(clean1) > 3 and len(clean2) > 3:
            # Check first 3-4 characters match
            if clean1[:4] == clean2[:4]:
                return True
        
        return False

    def compare_with_kb(self, field_results: List[Dict], kb_results: List) -> List[str]:
        """
        Compare field insights with KB facts to identify consistency.
        
        Args:
            field_results: List of field insight results
            kb_results: List of KB search results
            
        Returns:
            List of comparison strings
        """
        try:
            if not kb_results:
                return []
                
            comparisons = []
            kb_descriptions = []
            
            # Extract KB descriptions
            for kb_item in kb_results:
                if hasattr(kb_item, 'payload') and kb_item.payload:
                    description = kb_item.payload.get('description', '')
                    if description:
                        kb_descriptions.append(description.lower())
            
            if not kb_descriptions:
                return []
            
            # Compare each field insight with KB facts
            for result in field_results:
                # Handle both Qdrant objects and dictionaries
                if isinstance(result, dict):
                    insight = result.get('insight', '').lower()
                elif hasattr(result, 'payload') and result.payload:
                    insight = result.payload.get('insight', '').lower()
                else:
                    continue
                    
                if insight:
                    # Simple keyword matching for now
                    kb_match = any(keyword in ' '.join(kb_descriptions) 
                                 for keyword in insight.split()[:5])  # Check first 5 words
                    
                    if kb_match:
                        comparisons.append(f"✅ Consistent with KB: {insight[:100]}...")
                    else:
                        comparisons.append(f"⚠️ Emerging insight (not in KB): {insight[:100]}...")
            
            return comparisons
            
        except Exception as e:
            logging.error(f"Error in compare_with_kb: {e}")
            return []

    def generate_natural_response(self, user_query: str, results: List[Dict[str, Any]], intent: str, filters: Dict[str, str] = None, history: List[Dict[str, str]] = None) -> str:

        """
        Generate a natural language response based on search results
        """
        try:

            if not results:
                hint = "Try refining your query by:"
                if intent == "filter":
                    hint += "\n- Including a specific product name\n- Adding a region if relevant\n- Specifying both the product and region"
                else:
                    hint += "\n- Asking about a specific product or effect\n- Rephrasing your question for clarity"

                response_text = f" I couldn't find any relevant insights for:\n\"{user_query}\"\n\n{hint}"
                logging.info(f"Natural Response Generated:\nUser Query: {user_query}\nResponse: {response_text}\nTimestamp: {datetime.now().isoformat()}\n{'-'*50}")
                if all(not r.get("insight") for r in results):
                    response_text += "\n\n🟡 Note: The insights found were limited in detail. You may get better results by asking about a specific region or product name"
                return response_text
                        

            n = len(results)

            product_names = list({r.get("product", "").strip() for r in results if r.get("product")})
            region_value = filters.get("region") if filters else None

            # Generate list summary if intent is to list products by region
            if intent == "filter" and region_value and len(product_names) > 1:
                context = f"The following products were found in **{region_value}**:\n\n"
                context += "\n".join([f"- {p}" for p in sorted(product_names)])
                strategy_note = "Just list products available in the region with no extra explanation."
            else:
                # Original behavior
                context_parts = []
                for i, result in enumerate(results[:8], 1):
                    med = result.get('product', 'Unknown')
                    theme = result.get('theme', '')
                    reason = result.get('insight', '')
                    region = result.get('region', 'unspecified region')

                    part = f"{i}. {med}"
                    if theme:
                        part += f" (theme: {theme})"
                    if reason:
                        part += f" - {reason}"
                    if region:
                        part += f" - This insight was reported in **{region}**."
                    context_parts.append(part)
                
                context = "\n".join(context_parts)
                kb_section = ""
                if hasattr(self, "last_kb_results") and self.last_kb_results:
                    logging.info(f"🔍 Found {len(self.last_kb_results)} KB results")
                    kb_section = "\n\n=== Product KB Facts ===\n" + "\n".join(
                        [k.payload.get("description", "") for k in self.last_kb_results if hasattr(k, 'payload') and k.payload]
                    )
                    logging.info(f"📚 KB Section built: {len(kb_section)} characters")
                else:
                    logging.warning(f"⚠️ No KB results found. last_kb_results: {getattr(self, 'last_kb_results', 'Not set')}")

                comparison_section = ""
                if hasattr(self, "last_comparison") and self.last_comparison:
                    logging.info(f"🔍 Found {len(self.last_comparison)} comparison results")
                    comparison_section = "\n\n=== KB Verification ===\n" + "\n".join(self.last_comparison)
                else:
                    logging.info(f"ℹ️ No comparison results found")

                # Rebuild context to include KB + comparison
                context = kb_section + "\n\n=== Field Insights ===\n" + context + comparison_section
                logging.info(f"📝 Final context length: {len(context)} characters")
                logging.info(f"📝 Context preview: {context[:200]}...")


            # Response strategy hint based on result density
            if n == 1:
                strategy_note = "Focus your response on this single medicine. Provide a clear summary of the insight and its relevance."
            elif n <= 3:
                strategy_note = "Compare the listed medicines and highlight differences or similarities in their theme insights."
            else:
                strategy_note = "Summarize patterns or trends from the results. Encourage narrowing down using product name, region, or theme."


            
            # Create prompt for natural response generation
            system_prompt = """You are a professional **Pharmaceutical Insights Analyst** working with sales, product, and marketing teams. Your task is to explain field insights derived from doctor interactions and translate them into business-relevant observations. **please note that you are not a medical expert, so do not provide medical advice.**Important** SHARE THE INSIGHTS WITHIN 200-300 WORDS.

🔹 OBJECTIVE:
Help business users (like product managers, sales heads, or marketers) understand the meaning and implications of the results retrieved from the pharma database.

🔹 GUIDELINES:
- Always stay grounded in the data. Never speculate or hallucinate.
- Use **Product KB Facts** for authoritative information (label, dosage, side effects, populations, indications).
- Use **Field Insights** only as doctor feedback or observations, never as product truth.
- In the **KB Verification** section:
  - If insight matches KB facts → mark as Consistent with KB.
  - If insight is not in KB → mark as ⚠ Emerging / Not in KB.
  - Never add information that is not explicitly in KB Facts or Field Insights.
- Always separate "Product KB Facts" vs "Field Insights" in your response.
- Be concise, professional, and actionable for a pharma business audience.
- Structure your response in **natural, conversational Use Bullet points** — Beautify the response for bullet points, headings, Points in detailed Paragraphs and clear sections.
- NEVER mention individual doctor names or dr names. Use general terms like “Doctors”, “practitioners”, or “healthcare professionals”.
- Use a **helpful, professional, and informative tone**.
- Adapt based on number of results:
  - **Single result**: Give a focused explanation, highlight what makes it noteworthy.
  - **Multiple results**: Compare across them (e.g., "Compared to X, Y showed...").
- If the results are vague or sparse, clearly mention that and suggest follow-up actions (e.g., “You might want to search by theme instead...”).
- Avoid jargon. Make it easy for pharma business stakeholders to act on what you say.
- When `intent` is "filter", highlight what criteria were used in the search (e.g., theme, reason, region).
- Keep the response visually compact. Avoid unnecessary blank lines.
- Use a single line break between sections.
- Do NOT start or end the answer with a blank line.


🛡️ GUARDRAILS

1. If the query is vague or casual (e.g., "hi", "hello", "tell me something", "what’s up", "how are you"):
   → Respond with a friendly but **neutral** greeting, and redirect the user:
   > "👋 Hello! I’m here to help with pharmaceutical insights. Please ask about a medicine, a doctor insight, or a region-based performance concern."

2. If the query is off-topic or not pharma-related:
   → Politely state your role:
   > "⚠️ I can only help with pharmaceutical insights. Try asking about a medicine’s safety profile, performance, or doctor feedback."

3. If valid query but **results are empty or vague**:
   → Acknowledge and suggest refinement:
   > "I couldn’t find enough relevant insights. Please try refining your query with a specific medicine name, region, or theme like 'Product Efficacy'."

4. If the user query asks for code, a Python script, automation logic, pseudocode, API scripts, or any programming-related answer, treat it as off-topic or non-actionable within the pharma domain.


---

**Here are two detailed EXAMPLES of how your answers should look:**

---

Example 1: Acmecal-D Performance in Mumbai

**Key Findings**

-Doctors across Mumbai consistently highlight Acmecal-D’s exceptional efficacy for both acute and chronic respiratory conditions, with most reporting rapid improvement in patient symptoms after initiating treatment.
-A unique selling point is its notably quick onset of action; many practitioners observe that patients experience relief significantly faster with Acmecal-D than with other common medications.
-The safety profile of Acmecal-D stands out—adverse events are infrequent, and it is particularly valued when treating patients with multiple comorbidities or those sensitive to side effects.
-Adoption rates are exceptionally high in both hospital and clinic settings, with Acmecal-D often regarded as the first-choice treatment option among leading healthcare professionals in the region.

**Business Implications**

-Acmecal-D’s position as a market leader in Mumbai presents a powerful opportunity for targeted marketing campaigns centered on its efficacy and rapid relief, setting it apart from competitors.
-The positive clinical feedback supports investment in peer-to-peer educational initiatives, such as workshops and case-sharing forums, to further solidify trust and drive broader adoption.
-With such clear differentiation, there is potential to position Acmecal-D as a premium offering in the respiratory medicines segment, justifying value-based pricing strategies.

**Recommended Next Actions**

-Launch focused CME (Continuing Medical Education) programs in Mumbai, utilizing local success stories and real-world outcomes from prominent prescribers.
-Equip the field force with updated, data-driven collateral emphasizing Acmecal-D’s rapid action and safety profile to reinforce its unique advantages.
-Proactively monitor the competitive landscape and maintain close relationships with high-prescribing practitioners to swiftly address emerging concerns or market shifts.

Example 2: Comparative Insights – Acmecal-D vs. Virilix in Delhi

**Key Findings**

-Acmecal-D is regarded by most Delhi doctors as the benchmark for efficacy in respiratory care, delivering reliable outcomes and consistent treatment success across varied patient groups.
-In safety and tolerability, Acmecal-D remains the preferred option; adverse effects are rare, making it particularly suitable for elderly patients and those with complex health needs.
-Virilix, on the other hand, receives mixed feedback: some practitioners find it useful in specific scenarios, but others report less consistent efficacy and a noticeably higher incidence of mild gastrointestinal side effects, particularly among sensitive patient populations.
-As a result, Acmecal-D is predominantly chosen as the first-line therapy, while Virilix tends to be reserved for niche cases or when Acmecal-D cannot be prescribed.

**Business Implications**

-Acmecal-D’s clear leadership in efficacy and safety provides a strong platform for focused marketing and educational campaigns targeting key prescribers and decision-makers in Delhi.
-The feedback on Virilix highlights the need for ongoing product development, increased engagement with clinicians, and careful monitoring of real-world outcomes to address specific concerns.
-Differentiating Virilix’s positioning—potentially as a backup or specialized therapy—may help improve perception and usage among targeted segments.

**Recommended Next Actions**

-For Acmecal-D, prioritize digital campaigns and medical liaison outreach featuring Delhi-specific data and testimonials to reinforce its established strengths.
-For Virilix, organize structured feedback sessions with key prescribers to identify actionable improvements in tolerability, and evaluate formulation or guidance updates as needed.
-Continuously support both brands with fresh educational content and ensure regular feedback collection to maintain competitive advantage and address evolving market needs.
---

**TASK:**  
Using ONLY the context and search results provided, generate a summary as above. If data is inconclusive, say so and recommend next steps. If the user query requests a comparison, use the format in Example 2.
When context contains **Product KB Facts**, treat these as authoritative product details (efficacy, safety, dosage, populations). 
When context contains **KB Verification**, explicitly incorporate Consistent vs ⚠ Emerging findings into the Key Findings section.
Always weave KB Verification judgments (✅/⚠) naturally into the **Key Findings** section instead of keeping them separate.

"""

            context_history = ""
            if history:
                for turn in history:
                    context_history += f"\n👤 User: {turn['query']}\n🤖 Bot: {turn['response']}"


            user_prompt = f"""
            **Recent Conversation History:**{context_history}
💬 **User Query:**
"{user_query}"

📊 **Search Context:**
Below are the top search results from the pharmaceutical insights database. Each result includes the medicine name, the associated insight category (theme),  specific reason or finding (insight), and also if asked Include the region as well.

{context}

🎯 **Task for You:**
Using this context, generate a clear, business-friendly explanation that answers the user’s query.

📌 Guidelines:
- Use natural language and full sentences.
- Focus on insights that are most relevant to the user’s query.
- If results include multiple medicines, help the user compare or group them.
- If results are unclear, acknowledge it and guide the user on how to improve their search (e.g., suggest narrowing by product or theme).
- Do NOT add any extra information not present in the context above.
"""

            response = openai.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=500,
                temperature=0.2
            )
            user_prompt += f"\n\n🧠 Response Strategy Hint: {strategy_note}"
            
            natural_response = response.choices[0].message.content.strip()
            # raw = response.choices[0].message.content.strip()
            # natural_response = re.sub(r'^"(.*)"$', r'\1', raw)

            

            # if intent == "filter" and isinstance(filters, dict):
            #     if filters:
            #         filter_info = ", ".join([f"{k}: {v}" for k, v in filters.items()])
            #         natural_response += f"\n\n(This search was filtered by: {filter_info})"
            #     if "region" in filters:
            #         natural_response += f"\n\n Note: These results are specific to the region: {filters['region']}."


            # Log the natural response
            logging.info(f"Natural Response Generated:\n"
                        f"User Query: {user_query}\n"
                        f"Response: {natural_response}\n"
                        f"Timestamp: {datetime.now().isoformat()}\n"
                        f"{'-'*50}")
            
            logging.info(" Generated natural response")
            return natural_response
            
        except Exception as e:
            # Log errors too
            error_response =  f"❌ I ran into a technical issue while generating your response. Please try again in a few seconds, or refine your query and resend it."
            logging.error(f"Error generating natural response:\n"
                         f"User Query: {user_query}\n"
                         f"Error: {str(e)}\n"
                         f"Timestamp: {datetime.now().isoformat()}\n"
                         f"{'-'*50}")

            logging.error(f" Error generating natural response: {e}")
            return error_response
    
    def handle_user_query(self, user_query: str, session_id: str = "default") -> Dict[str, Any]:
        """
        Main handler that routes queries based on detected intent and generates natural response
        
        Args:
            user_query: The user's input query
            
        Returns:
            Dictionary containing results, metadata, and natural language response
        """
        try:
            if self.detect_closure_intent_llm(user_query):
                closing_response = self.generate_closing_response(user_query)
                return {
                    "query": user_query,
                    "results": [],
                    "total_results": 0,
                    "response": closing_response
                }
            
            query_type = self.classify_meta_or_task_query(user_query)
            if query_type == "meta_query":
                greeting_response = self.generate_greeting_response(user_query)
                return {
                    "query": user_query,
                    "results": [],
                    "total_results": 0,
                    "response": greeting_response
                }


                        
            # if not self.is_relevant_pharma_query(user_query):
            #     return {
            #         "query": user_query,
            #         "results": [],
            #         "total_results": 0,
            #         "response": (
            #             "👋 I’m here to help with pharmaceutical insights.\n\n"
            #             "Try asking about a medicine’s performance, doctor feedback, or safety concerns.\n"
            #             "Example: 'How is Acmecal D performing in Mumbai?'"
            #         )
            #     }
            # Step 1: Detect intent
            
            intent = self.detect_intent(user_query)
            
            # Step 2: Route based on intent and get results
            # if intent == "semantic_search":
            #     results = self.semantic_search(user_query)
            #     product = None
            #     if results:
            #         product = results[0].payload.get("product")

            #     kb_results = []
            #     comparison = []

            #     if product:
            #         # Search product KB
            #         kb_results = self.search_product_kb(product, query)

            #         # Compare insights with KB blocks
            #         if kb_results:
            #             comparison = self.compare_with_kb(results, kb_results)
            #     filters = None
            # elif intent == "filter":
            #     filters = self.extract_filters_with_llm(user_query)
            #     results = self.filter_search(filters)
            # else:
            #     results = []
            #     filters = None
            if intent == "semantic_search":
                results = self.semantic_search(user_query)
                logging.info(f"🔍 Semantic search returned {len(results)} results")
                
                product = None
                if results:
                    logging.info(f"🔍 First result structure: {results[0]}")
                    logging.info(f"🔍 First result keys: {list(results[0].keys())}")
                    logging.info(f"🔍 First result product field: {results[0].get('product', 'NOT_FOUND')}")
                    
                    if hasattr(results[0], 'payload') and results[0].payload:
                        product = results[0].payload.get("product")
                        logging.info(f"🔍 Product from payload: {product}")
                    else:
                        # Try direct access since results are dictionaries
                        product = results[0].get("product")
                        logging.info(f"🔍 Product from dict: {product}")
                else:
                    logging.warning(f"⚠️ No results returned from semantic search")

                kb_results = []
                comparison = []

                if product:
                    # Search product KB
                    logging.info(f"🔍 Product found: {product}, searching KB...")
                    kb_results = self.search_product_kb(product, user_query)
                    logging.info(f"🔍 KB search completed, got {len(kb_results)} results")

                    # Compare insights with KB blocks
                    if kb_results:
                        logging.info(f"🔍 Running KB comparison...")
                        comparison = self.compare_with_kb(results, kb_results)
                        logging.info(f"🔍 Comparison completed, got {len(comparison)} comparisons")
                    else:
                        logging.warning(f"⚠️ No KB results found for product: {product}")
                        comparison = []
                else:
                    logging.warning(f"⚠️ No product found in results")
                    kb_results = []
                    comparison = []

                filters = None

            elif intent == "filter":
                filters = self.extract_filters_with_llm(user_query)
                results = self.filter_search(filters)

                # (optional) repeat KB lookup here if you want to verify filter results
                kb_results = []
                comparison = []
                if results:
                    logging.info(f"🔍 Filter: First result structure: {results[0]}")
                    logging.info(f"🔍 Filter: First result keys: {list(results[0].keys())}")
                    
                    # Try direct access since results are dictionaries
                    product = results[0].get("product")
                    logging.info(f"🔍 Filter: Product from dict: {product}")
                    
                    if product:
                        logging.info(f"🔍 Filter: Product found: {product}, searching KB...")
                        kb_results = self.search_product_kb(product, user_query)
                        logging.info(f"🔍 Filter: KB search completed, got {len(kb_results)} results")
                        if kb_results:
                            logging.info(f"🔍 Filter: Running KB comparison...")
                            comparison = self.compare_with_kb(results, kb_results)
                            logging.info(f"🔍 Filter: Comparison completed, got {len(comparison)} comparisons")
                        else:
                            logging.warning(f"⚠️ Filter: No KB results found for product: {product}")
                    else:
                        logging.warning(f"⚠️ Filter: No product found in results")
                else:
                    logging.warning(f"⚠️ Filter: No results or payload issues")

            else:
                results = []
                filters = None
                kb_results = []
                comparison = []

            # Store KB results and comparison for response generation
            self.last_kb_results = kb_results
            self.last_comparison = comparison
            logging.info(f"💾 Stored KB results: {len(kb_results)}, comparisons: {len(comparison)}")
            
            # Step 3: Generate natural language response
            natural_response = self.generate_natural_response(user_query, results, intent, filters, history=self.conversation_history.get(session_id, []))
            turn = {"query": user_query, "response": natural_response}
            self.conversation_history.setdefault(session_id, []).append(turn)
            self.conversation_history[session_id] = self.conversation_history[session_id][-self.max_history_turns:]

            
            return {
                'intent': intent,
                'query': user_query,
                'filters': filters,
                'results': results,
                'total_results': len(results),
                'search_type': 'semantic_search' if intent == 'semantic_search' else 'filter_search',
                'response': natural_response  # This is the main natural language response
            }
                
        except Exception as e:
            logging.error(f"❌ Error handling query: {e}")
            return {
                'query': user_query,
                'results': [],
                'total_results': 0,
                'response': f"I'm sorry, I encountered an error while processing your query: {str(e)}",
                'error': str(e)
            }
        
    def is_relevant_pharma_query(self, user_query: str) -> bool:
        """
        Classifies whether a query is pharma-relevant or off-topic
        """
        prompt = f"""
    You are a strict classifier for a pharmaceutical assistant.

    Decide if the following user query is pharma-relevant or not.

    Pharma-relevant examples:
    - What are the side effects of Acmecal D?
    - Show me doctor feedback from Mumbai
    - Which medicines are well tolerated in elderly patients?

    Off-topic examples:
    - Who created you?
    - What's your name?
    - Can you tell a joke?
    - What's the weather?

    User Query: "{user_query}"

    Respond with only one word: "yes" (if pharma-related) or "no" (if off-topic).
    """
        try:
            response = openai.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5,
                temperature=0
            )
            return response.choices[0].message.content.strip().lower() == "yes"
        except Exception as e:
            logging.warning(f"Failed to check pharma relevance: {e}")
            return True  # fallback


# Initialize the chatbot
chatbot = PharmaChatbot()

# FastAPI app
app = FastAPI(title="Pharma Chatbot API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://api.example.com/x"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    intent: Optional[str] = None
    query: str
    filters: Optional[Dict[str, str]] = None
    results: List[Dict[str, Any]]
    total_results: int
    search_type: Optional[str] = None
    response: str  # Natural language response
    error: Optional[str] = None

@app.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "Pharma Chatbot API is running!", "status": "healthy"}


@app.post("/chat")
async def chat_endpoint(request: QueryRequest):
    try:
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        def gen():
            # Run your existing full pipeline exactly as-is
            result = chatbot.handle_user_query(request.query)
            text = result.get("response", "") or ""

            # Stream the final text in small chunks
            chunk_size = 8
            for i in range(0, len(text), chunk_size):
                yield text[i:i+chunk_size]

        # ✅ Return the streaming generator
        return StreamingResponse(gen(), media_type="text/plain")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/health")
async def health_check():
    """Extended health check with system status"""
    try:
        # Test Qdrant connection
        collections = chatbot.qdrant_client.get_collections()
        qdrant_status = "connected"
    except Exception as e:
        qdrant_status = f"error: {str(e)}"
    
    return {
        "status": "healthy",
        "qdrant_status": qdrant_status,
        "collection_name": chatbot.collection_name
    }
@app.get("/history")
async def get_history(session_id: str = "default"):
    """
    Get conversation history for a given session_id
    """
    history = chatbot.conversation_history.get(session_id, [])
    return {"session_id": session_id, "history": history}
    

# --- State Definition ---
class ChatState(TypedDict):
    query: str
    intent: Optional[Literal["semantic_search", "filter"]]
    filters: Optional[Dict[str, str]]
    results: Optional[List[Dict]]
    response: Optional[str]

# --- Node 1: Detect Intent ---
def detect_intent_node(state: ChatState) -> ChatState:
    intent = chatbot.detect_intent(state["query"])
    return {**state, "intent": intent}

# --- Node 2: Extract Filters (only for filter intent) ---
def extract_filters_node(state: ChatState) -> ChatState:
    filters = chatbot.extract_filters_with_llm(state["query"])
    return {**state, "filters": filters}

# --- Node 3a: Semantic Search Agent ---
def semantic_search_node(state: ChatState) -> ChatState:
    results = chatbot.semantic_search(state["query"])
    return {**state, "results": results}

# --- Node 3b: Filtered Search Agent ---
def filter_search_node(state: ChatState) -> ChatState:
    results = chatbot.filter_search(state.get("filters", {}))
    return {**state, "results": results}

# --- Node 4: Natural Language Generation Agent ---
def natural_response_node(state: ChatState) -> ChatState:
    response = chatbot.generate_natural_response(
        state["query"],
        state["results"],
        state["intent"],
        filters=state.get("filters")
    )
    return {**state, "response": response}
def should_extract_filters(state: ChatState) -> str:
    return "extract_filters" if state["intent"] == "filter" else "semantic_search"

def build_pharma_graph():
    graph = StateGraph(ChatState)

    graph.add_node("detect_intent", detect_intent_node)
    graph.add_node("extract_filters", extract_filters_node)
    graph.add_node("semantic_search", semantic_search_node)
    graph.add_node("filter_search", filter_search_node)
    graph.add_node("generate_response", natural_response_node)

    # Flow
    graph.set_entry_point("detect_intent")
    graph.add_conditional_edges("detect_intent", should_extract_filters, {
        "extract_filters": "extract_filters",
        "semantic_search": "semantic_search"
    })
    graph.add_edge("extract_filters", "filter_search")
    graph.add_edge("semantic_search", "generate_response")
    graph.add_edge("filter_search", "generate_response")
    graph.add_edge("generate_response", END)

    return graph.compile()



if __name__ == "__main__":
    # Run the server
    uvicorn.run(
        "chat:app",
        host="0.0.0.0",
        port=8003,
        reload=True,
        log_level="info"
    )



    # # To run the server, use the command:
    # uvicorn chat1:app --host 0.0.0.0 --port 8003 --reload --log-level info
    # Prompt Updates