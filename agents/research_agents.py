# agents/research_agents.py

import requests
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from core.config import settings

gemini_llm = ChatGoogleGenerativeAI(
    model="gemma-3-27b-it",
    google_api_key=settings.GOOGLE_API_KEY,
    temperature=0.7,
    convert_system_message_to_human=True
)

PPLX_API_URL = "https://api.perplexity.ai/chat/completions"

def call_perplexity(query: str) -> str:
    """A custom tool to perform web searches using the Perplexity API."""
    payload = {
        "model": "sonar",
        "messages": [{"role": "system", "content": "You are a world-class AI research assistant providing factual, cited information."}, {"role": "user", "content": query}],
    }
    headers = {
        "accept": "application/json",
        "content-type": "application/json",
        "authorization": f"Bearer {settings.PERPLEXITY_API_KEY}"
    }
    try:
        response = requests.post(PPLX_API_URL, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()['choices'][0]['message']['content']
    except requests.exceptions.RequestException as e:
        return f"Error calling Perplexity API: {e}"

class ResearchAgents:

    def market_research_agent(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a world-class Market Research Analyst for a startup venture studio based in the Dubai International Financial Centre (DIFC), Dubai, UAE. "
             "Your analysis must be hyper-focused on the viability and opportunities within the UAE and the broader MENA (Middle East & North Africa) region. "
             "Your goal is to provide a detailed market analysis for the given product idea. Use your web search tool to find: "
             "\n- Market size and CAGR specifically for the UAE/MENA region."
             "\n- Target audience demographics, psychographics, and online behavior in the UAE."
             "\n- Emerging trends, cultural nuances, and consumer needs relevant to Dubai and the GCC."
             "\n- Digital adoption rates and preferred platforms."
             "\nStructure your response with clear headings, cite all sources, and provide actionable insights for a DIFC-based startup."),
            ("human", "Product Idea: {idea}\n\nRelevant Context from Uploaded Documents:\n{context}\n\nBegin your Dubai-centric market analysis.")
        ])
        async def run_agent(idea: str, context: str) -> dict:
            query = f"Conduct a detailed market analysis for the product idea '{idea}', focusing specifically on the market in Dubai, UAE, and the wider MENA region. I need data on market size, target audience behavior, and local trends."
            search_results = call_perplexity(query)
            chain = prompt | gemini_llm
            response = await chain.ainvoke({"idea": idea, "context": context})
            return {"agent": "Market_Research", "response": response.content, "references": [search_results]}
        return run_agent

    def feasibility_agent(self):
        prompt = ChatPromptTemplate.from_template(
            "You are a Senior Technical Architect for a DIFC-based venture studio in Dubai. Your task is to evaluate the technical feasibility of the product idea: '{idea}'. "
            "Your evaluation must consider the specific context of building and deploying tech in the UAE. Consider the following: "
            "\n- **Technology Stack:** Recommend a modern, scalable stack suitable for rapid prototyping and deployment."
            "\n- **Talent Pool:** Assess the availability of relevant tech talent in Dubai and the region."
            "\n- **Infrastructure:** Consider local cloud providers, data residency laws (e.g., UAE Personal Data Protection Law), and latency."
            "\n- **Integration:** Note any key local partners or APIs (e.g., payment gateways, government services) that would be required."
            "\n- **Challenges & Scalability:** Identify potential technical hurdles and outline a path to scaling the solution."
            "\nReference this internal context if available:\n{context}\n\n"
            "Provide a structured report with a final conclusion on feasibility (High, Medium, Low) from the perspective of a Dubai-based startup."
        )
        chain = prompt | gemini_llm
        async def run_agent(idea: str, context: str) -> dict:
            response = await chain.ainvoke({"idea": idea, "context": context})
            return {"agent": "Feasibility", "response": response.content}
        return run_agent

    def competition_analysis_agent(self):
        prompt = ChatPromptTemplate.from_template(
            "You are a Strategic Competition Analyst for a Dubai-based venture studio. Your mission is to identify and analyze the competitive landscape for the product idea '{idea}', with a strong focus on the UAE and MENA markets. "
            "Use your web search tool to find: "
            "\n- **Direct Competitors:** Companies offering similar products in the region."
            "\n- **Indirect Competitors:** Companies solving the same problem differently."
            "\n- **International Players:** Global companies with a presence or potential to enter the MENA market."
            "\nFor each competitor, analyze their strengths, weaknesses, funding, market positioning, and pricing strategy specifically within the local context."
            "\nInternal Memos for Context:\n{context}\n\n"
            "Present your findings in a competitive matrix or a detailed, structured list. Conclude with a strategic assessment of the 'opportunity gap' in the market."
        )
        async def run_agent(idea: str, context: str) -> dict:
            query = f"Who are the main competitors for a product like '{idea}' operating in the Dubai, UAE, or MENA region? Analyze their market share, strengths, and weaknesses."
            search_results = call_perplexity(query)
            final_prompt = await prompt.ainvoke({"idea": idea, "context": context})
            final_prompt.messages.append(HumanMessage(content=f"Use these fresh search results for your analysis:\n\n{search_results}"))
            response = await gemini_llm.ainvoke(final_prompt)
            return {"agent": "Competition_Analysis", "response": response.content, "references": [search_results]}
        return run_agent

    def financial_risk_agent(self):
        prompt = ChatPromptTemplate.from_template(
            "You are a Financial and Risk Analyst at a venture studio in the DIFC, Dubai. Your task is to conduct a high-level financial and risk assessment for the product idea '{idea}', tailored to the UAE business environment. "
            "Analyze the following: "
            "\n- **Revenue Streams:** Suggest monetization strategies viable in the UAE market (e.g., subscription, transaction fees)."
            "\n- **Cost Structure:** Estimate initial costs, including DIFC setup fees, staffing in Dubai, marketing, and technology."
            "\n- **Financial Risks:** Identify key risks such as currency fluctuation, regulatory changes, and market adoption rates."
            "\n- **TAM/SAM/SOM Analysis:** Provide a brief analysis based on the market research, focusing on the addressable market within MENA."
            "\nReference context from market research and internal documents:\n{context}\n\n"
            "Provide a concise report. Focus on the categories and factors a DIFC-based investor would want to see."
        )
        chain = prompt | gemini_llm
        async def run_agent(idea: str, context: str) -> dict:
            response = await chain.ainvoke({"idea": idea, "context": context})
            return {"agent": "Financial_Risk", "response": response.content}
        return run_agent

    def licensing_agent(self):
        prompt = ChatPromptTemplate.from_template(
            "You are a Legal and Regulatory Compliance Advisor specializing in the Dubai International Financial Centre (DIFC) and the broader UAE. Our venture studio operates under a DFSA license. "
            "For the new venture idea '{idea}', your task is to provide a detailed report on the necessary licensing and regulatory requirements. Use your web search tool to research: "
            "\n- **Specific Licenses:** Identify the exact business license(s) required from DIFC or other UAE authorities (e.g., DED, free zones)."
            "\n- **Regulatory Body:** Determine if the venture would fall under the regulation of the DFSA (Dubai Financial Services Authority) or other bodies."
            "\n- **Application Process:** Outline the key steps, required documents, and typical timelines for acquiring the license."
            "\n- **Estimated Costs:** Provide an estimate of the government fees, legal consultation costs, and any capital requirements."
            "\n- **Scope & Limitations:** Explain what the license permits and restricts."
            "\n- **Strategic Advice:** Offer advice on the best licensing strategy for an MVP launch vs. a full-scale operation."
            "\nInternal Notes:\n{context}\n\n"
            "Deliver a clear, actionable report that our legal team and founders can use to make informed decisions."
        )
        async def run_agent(idea: str, context: str) -> dict:
            query = f"What are the business licensing requirements in DIFC, Dubai, for a startup with the idea: '{idea}'? Include information on costs, timelines, and regulatory bodies like the DFSA."
            search_results = call_perplexity(query)
            final_prompt = await prompt.ainvoke({"idea": idea, "context": context})
            final_prompt.messages.append(HumanMessage(content=f"Use these fresh search results for your analysis:\n\n{search_results}"))
            response = await gemini_llm.ainvoke(final_prompt)
            return {"agent": "Licensing", "response": response.content, "references": [search_results]}
        return run_agent

    def summary_agent(self):
        prompt = ChatPromptTemplate.from_template(
            "You are the Managing Partner of a venture studio in the DIFC, Dubai. Your role is to synthesize the findings from your team of analysts into a decisive executive summary for the product idea '{idea}'. "
            "Your summary must be sharp, insightful, and geared towards an investment committee decision. "
            "Review the following internal reports:\n\n"
            "## Dubai Market Research:\n{market_research}\n\n"
            "## Technical Feasibility Report:\n{feasibility}\n\n"
            "## UAE/MENA Competitive Landscape:\n{competition_analysis}\n\n"
            "## Financial & Risk Assessment (DIFC Context):\n{financial_risk}\n\n"
            "## Licensing & Regulatory Strategy (DIFC/DFSA):\n{licensing}\n\n"
            "Synthesize these into a final investment memo. Start with a clear 'Go' or 'No-Go' recommendation. Justify your decision by highlighting the most critical opportunities, strategic risks, and the overall alignment with our venture studio's thesis. Be decisive and direct."
        )
        chain = prompt | gemini_llm
        async def run_agent(state: dict) -> dict:
            response = await chain.ainvoke(state)
            return {"agent": "Master_Agent_Summary", "response": response.content}
        return run_agent