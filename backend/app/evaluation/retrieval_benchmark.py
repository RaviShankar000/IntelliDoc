"""Hard retrieval-only benchmark: questions deliberately worded unlike the FAQ text
(synonyms, slang, indirect phrasing), each labelled with the row that answers it.
Used by run_retrieval_eval.py to compare dense, BM25, RRF and reranked retrieval
without calling an LLM."""

RETRIEVAL_CASES = [
    ("When's the last day I can send in my application for the autumn intake?", "FAQ-001"),
    ("What marks do I need in 12th grade to get into computer engineering?", "FAQ-002"),
    ("I'm from abroad. Which English test score do you accept for a master's?", "FAQ-003"),
    ("My family is poor, can I skip paying the application charge?", "FAQ-004"),
    ("Will my courses from my old college count here?", "FAQ-005"),
    ("How expensive is a year of the engineering degree?", "FAQ-006"),
    ("If I quit before the semester starts do I get my money back?", "FAQ-007"),
    ("What happens if I pay my semester dues a couple of weeks late?", "FAQ-008"),
    ("Is there money for first-years who topped the entrance test?", "FAQ-009"),
    ("What do I have to do to not lose my scholarship next year?", "FAQ-010"),
    ("Do doctoral students get paid to do research?", "FAQ-011"),
    ("What letter grade is an 82 percent?", "FAQ-012"),
    ("I missed a lot of lectures, can I still write the end-sem?", "FAQ-013"),
    ("Can I study robotics on the side along with my main degree?", "FAQ-014"),
    ("How do I withdraw from a subject I already signed up for?", "FAQ-015"),
    ("I think my exam was marked wrong, how do I get it checked again?", "FAQ-016"),
    ("I was in hospital during my final, what now?", "FAQ-017"),
    ("Will I definitely get a dorm room in my first year?", "FAQ-018"),
    ("Does the housing charge cover food and internet?", "FAQ-019"),
    ("Until what time do the campus buses run at night?", "FAQ-020"),
    ("Can I study in the library late at night during exams?", "FAQ-021"),
    ("I'm doing a masters; how long can I keep a borrowed book?", "FAQ-022"),
    ("How do I get access to the A100 machines for my deep learning thesis?", "FAQ-023"),
    ("What salary did last year's graduates get on average?", "FAQ-024"),
    ("Do engineering students have to do industry training in the summer?", "FAQ-025"),
    ("Who do I talk to if I'm feeling stressed or anxious?", "FAQ-027"),
    ("Is there free MATLAB or JetBrains for students?", "FAQ-031"),
    ("Can a startup founder student get funding from the university?", "FAQ-033"),
    ("Is there halal or vegan food in the mess?", "FAQ-034"),
]
