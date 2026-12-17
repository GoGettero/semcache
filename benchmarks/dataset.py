"""Synthetic customer-support workload: groups of paraphrases that share one intent.

Some intents are deliberately close (reset password vs change password) so the
benchmark measures false hits, not just hit rate.
"""
INTENTS = {
    "reset_password": [
        "How do I reset my password?",
        "I forgot my password, how can I reset it?",
        "Reset password steps",
        "how to reset password",
        "Can you help me reset my account password?",
    ],
    "change_password": [
        "How do I change my password while logged in?",
        "Change my password from settings",
        "I want to change my current password",
    ],
    "refund_policy": [
        "What is your refund policy?",
        "Can I get a refund?",
        "How do refunds work?",
        "refund policy details",
        "Do you offer refunds on orders?",
    ],
    "shipping_time": [
        "How long does shipping take?",
        "What is the shipping time?",
        "When will my order arrive?",
        "Shipping time estimate",
        "how long until my package ships",
    ],
    "international_shipping": [
        "Do you ship internationally?",
        "Can you ship to Nigeria?",
        "International shipping options",
        "Do you deliver outside the US?",
    ],
    "cancel_order": [
        "How do I cancel my order?",
        "Cancel my order please",
        "I want to cancel an order I placed",
        "Can I cancel my order?",
    ],
    "track_order": [
        "How can I track my order?",
        "Where is my order? I want to track it",
        "Track order status",
        "order tracking",
    ],
    "delete_account": [
        "How do I delete my account?",
        "Delete my account permanently",
        "I want to close and delete my account",
    ],
    "update_email": [
        "How do I update my email address?",
        "Change the email on my account",
        "update account email",
    ],
    "payment_methods": [
        "What payment methods do you accept?",
        "Can I pay with PayPal?",
        "Which payment methods are accepted?",
        "Do you accept credit cards?",
    ],
    "store_hours": [
        "What are your store hours?",
        "When is the store open?",
        "store opening hours",
    ],
    "python_list_sort": [
        "How do I sort a list in Python?",
        "Sort a python list",
        "python sort list example",
    ],
    "python_dict_sort": [
        "How do I sort a dictionary by value in Python?",
        "python sort dict by values",
    ],
    "explain_recursion": [
        "Explain recursion in simple terms",
        "What is recursion?",
        "recursion explained simply",
    ],
    "explain_big_o": [
        "Explain Big O notation",
        "What is Big O notation?",
        "big o notation explained",
    ],
}


def workload(repeats: int = 4, seed: int = 7):
    """Return a shuffled list of (prompt, intent) with each paraphrase repeated."""
    import random

    rng = random.Random(seed)
    items = [(p, intent) for intent, ps in INTENTS.items() for p in ps for _ in range(repeats)]
    rng.shuffle(items)
    return items
