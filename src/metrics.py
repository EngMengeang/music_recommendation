"""Scores for a top-10 recommendation list."""


def score(recommended, answers):
    """recommended: 10 artists per user. answers: set of artists each user really played later.

    precision@10 = how many of the 10 were played (as a share)
    hit@10       = share of users with at least 1 correct artist
    """
    precision, hit, users = 0, 0, 0
    for items, truth in zip(recommended, answers):
        if not truth:  # nothing to guess for this user
            continue
        correct = len(set(items) & truth)
        precision += correct / 10
        hit += correct > 0
        users += 1
    return {"precision@10": round(precision / users, 3), "hit@10": round(hit / users, 3), "users": users}
