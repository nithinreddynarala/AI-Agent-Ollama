import chromadb

chunks = {
    "c0": "Leave Policy - Maternity Leave\nMaternity leave is 26 weeks of paid leave for the first two children.",
    "c1": "Medical Policy - Maternity Cover\nHospitalization for childbirth is covered up to 75,000 rupees.",
    "c2": "Travel Expense - Reimbursement\nSubmit expense claims within 30 days of the trip. Approved claims are reimbursed within 7 working days.",
    "c3": "Tech Docs - Deployment Windows\nProduction deployments are allowed on Tuesdays and Thursdays between 11 AM and 4 PM.",
}

ids = list(chunks.keys())
documents = list(chunks.values())

chroma = chromadb.Client()

zorvex_collection = chroma.create_collection(
    name = "zorvex_technology"
)

zorvex_collection.add(
    ids = ids,
    documents = documents 
)

response = zorvex_collection.query(
    query_texts = ["when is the production deployment allowed?"],
    n_results = 1
)

print(response)