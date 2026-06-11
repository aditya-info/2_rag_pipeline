"""
RAG Pipeline - LangChain + FAISS
Domain: Healthcare & Financial documents
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import torch
import os

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL   = "google/flan-t5-base"
VECTORSTORE_PATH = "vectorstore/faiss_index"


# ── Sample documents (healthcare + finance) ──────────────────────────────────
DOCUMENTS = [
    # Healthcare
    "Hypertension, or high blood pressure, is a condition where the force of blood against artery walls is consistently too high. Normal blood pressure is below 120/80 mmHg. Stage 1 hypertension is 130-139/80-89 mmHg. It is managed through lifestyle changes and medication including ACE inhibitors, beta-blockers, and diuretics.",
    "Type 2 diabetes mellitus is a metabolic disorder characterized by high blood sugar, insulin resistance, and relative insulin deficiency. Fasting blood glucose above 126 mg/dL on two separate tests confirms diagnosis. First-line treatment is metformin combined with lifestyle modifications including diet and exercise.",
    "Cardiovascular disease (CVD) risk assessment uses the Framingham Risk Score, which considers age, sex, total cholesterol, HDL cholesterol, smoking status, and systolic blood pressure. A 10-year CVD risk above 10% is considered elevated and typically warrants statin therapy.",
    "Body Mass Index (BMI) is calculated as weight in kilograms divided by height in meters squared. BMI under 18.5 is underweight, 18.5-24.9 is normal, 25-29.9 is overweight, and 30 or above is obese. Obesity significantly increases risk of diabetes, hypertension, and cardiovascular disease.",
    "Chronic kidney disease (CKD) is classified into 5 stages based on Glomerular Filtration Rate (GFR). GFR above 90 is Stage 1, 60-89 is Stage 2, 30-59 is Stage 3, 15-29 is Stage 4, and below 15 is Stage 5 (kidney failure). Early detection through regular creatinine and urine protein testing is critical.",
    "Cholesterol management guidelines recommend LDL cholesterol below 100 mg/dL for high-risk patients, below 130 mg/dL for moderate-risk, and below 160 mg/dL for low-risk individuals. Statins are the primary medication class for LDL reduction and have demonstrated significant cardiovascular event reduction.",

    # Finance / Credit Risk
    "Credit risk is the probability that a borrower will default on a financial obligation. Key metrics include Probability of Default (PD), Loss Given Default (LGD), and Exposure at Default (EAD). Basel III requires banks to maintain minimum capital ratios to cover credit risk exposures.",
    "FICO scores range from 300 to 850. Scores below 580 are poor, 580-669 fair, 670-739 good, 740-799 very good, and 800 and above exceptional. Lenders use FICO scores to determine creditworthiness, interest rates, and loan approval decisions.",
    "Debt-to-Income (DTI) ratio is total monthly debt payments divided by gross monthly income. A DTI below 36% is considered healthy. Most mortgage lenders require DTI below 43%. High DTI is a strong predictor of loan default and financial stress.",
    "The Dodd-Frank Wall Street Reform and Consumer Protection Act was enacted in 2010 following the 2008 financial crisis. It established the Consumer Financial Protection Bureau (CFPB), introduced stress testing requirements for large banks, and created the Volcker Rule restricting proprietary trading.",
    "Value at Risk (VaR) is a statistical measure of potential loss in portfolio value over a defined period for a given confidence interval. A 1-day VaR of $1M at 95% confidence means there is a 5% chance of losing more than $1M in a single day. VaR is widely used in risk management but has limitations during tail risk events.",
    "Anti-Money Laundering (AML) regulations require financial institutions to monitor transactions for suspicious activity. Key indicators include large cash transactions, rapid movement of funds, transactions inconsistent with business profile, and structuring deposits below reporting thresholds. Violations can result in significant regulatory fines.",
]


def build_vectorstore(documents: list[str]) -> FAISS:
    """Chunk documents and build FAISS vectorstore."""
    print("Building vectorstore...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=60,
        separators=["\n\n", "\n", ". ", " "]
    )
    chunks = splitter.create_documents(documents)
    print(f"  Created {len(chunks)} chunks from {len(documents)} documents")

    print(f"  Loading embedding model: {EMBED_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)
    os.makedirs("vectorstore", exist_ok=True)
    vectorstore.save_local(VECTORSTORE_PATH)
    print(f"  Vectorstore saved to {VECTORSTORE_PATH}")
    return vectorstore


def load_vectorstore() -> FAISS:
    """Load existing FAISS vectorstore."""
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    return FAISS.load_local(VECTORSTORE_PATH, embeddings, allow_dangerous_deserialization=True)


def build_llm():
    """Load Flan-T5 as local LLM."""
    print(f"Loading LLM: {LLM_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)

    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        temperature=0.1,
        device=0 if torch.cuda.is_available() else -1
    )
    return HuggingFacePipeline(pipeline=pipe)


def build_rag_chain(vectorstore: FAISS, llm) -> RetrievalQA:
    """Build RetrievalQA chain with custom prompt."""
    prompt_template = """Use the following context to answer the question accurately and concisely.
If the answer is not in the context, say "I don't have enough information to answer this."

Context:
{context}

Question: {question}

Answer:"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )
    return chain


def query_rag(chain: RetrievalQA, question: str) -> dict:
    """Run a query through the RAG pipeline."""
    result = chain.invoke({"query": question})
    return {
        "question": question,
        "answer": result["result"],
        "source_chunks": [doc.page_content[:100] + "..." for doc in result["source_documents"]]
    }


def main():
    # Build or load vectorstore
    if os.path.exists(VECTORSTORE_PATH):
        print("Loading existing vectorstore...")
        vectorstore = load_vectorstore()
    else:
        vectorstore = build_vectorstore(DOCUMENTS)

    llm = build_llm()
    chain = build_rag_chain(vectorstore, llm)

    # Test queries
    questions = [
        "What blood pressure reading indicates Stage 1 hypertension?",
        "What is a healthy debt-to-income ratio for mortgage approval?",
        "How is Type 2 diabetes diagnosed using fasting blood glucose?",
        "What FICO score range is considered exceptional?",
        "What are the stages of chronic kidney disease based on GFR?",
        "What is Value at Risk and how is it used in risk management?",
    ]

    print("\n" + "="*60)
    print("RAG PIPELINE QUERY RESULTS")
    print("="*60)

    for question in questions:
        result = query_rag(chain, question)
        print(f"\nQ: {result['question']}")
        print(f"A: {result['answer']}")
        print(f"Sources: {result['source_chunks'][0]}")
        print("-"*60)


if __name__ == "__main__":
    main()
