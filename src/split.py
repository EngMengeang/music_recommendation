"""Split each user's history by time."""


def split_by_time(plays):
    """Oldest 80% of each user's plays = train, next 10% = valid, newest 10% = test."""
    plays = plays.sort_values(["user", "timestamp"], kind="stable")
    position = plays.groupby("user").cumcount() / plays.groupby("user")["user"].transform("size")

    train = plays[position < 0.8]
    valid = plays[(position >= 0.8) & (position < 0.9)]
    test = plays[position >= 0.9]
    return train, valid, test
