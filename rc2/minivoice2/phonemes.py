"""The sound inventory."""




VOWELS = "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split()
CONSONANTS = "B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split()
INVENTORY = ["<pad>", " ", ".", ",", "!", "?"] + CONSONANTS + [
    v + s for v in VOWELS for s in "012"]
PHONE_ID = {symbol: i for i, symbol in enumerate(INVENTORY)}
