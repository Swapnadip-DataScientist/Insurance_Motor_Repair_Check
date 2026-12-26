"""Simple policy rules. No machine learning here."""

SURVEY_LIMIT = 500              # BHD, a survey is needed above this
HIGH_VALUE_CAR = 20000          # BHD, sum insured


def check_rules(repair):
    """Returns the messages for one repair. An empty text means nothing to check."""
    messages = []
    if repair["loss_country"] != "BAHRAIN" and repair["gcc_extension"] == "N":
        messages.append("Accident outside Bahrain, but no GCC extension")
    if repair["loss_cause"] == "RIOT OR MALICIOUS DAMAGE" and repair["riot_cover"] == "N":
        messages.append("Riot or malicious damage, but no riot cover")
    if repair["cover"] == "WS" and repair["windscreen_cover"] == "N":
        messages.append("Windscreen claim, but no windscreen cover")
    if repair["quoted_cost"] > SURVEY_LIMIT:
        messages.append("Survey needed, quotation above BHD 500")
    if repair["cover"] != "TP" and repair["sum_insured"] > HIGH_VALUE_CAR:
        messages.append("High-value car")
    return "; ".join(messages)
