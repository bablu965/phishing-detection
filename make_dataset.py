import random, csv
random.seed(42)

phish_open = ["Urgent:", "Important notice:", "Security alert:", "Final warning:", "Action required:", "Dear customer,", "Attention user,", "Notice:"]
phish_core = [
 "your account has been suspended, verify your password immediately at {url}",
 "we detected unusual activity, confirm your banking details now at {url}",
 "your mailbox is full and will be disabled unless you sign in at {url}",
 "click this link to claim your prize before it expires {url}",
 "your bank account is locked, login to restore access {url}",
 "send your OTP to complete the account verification",
 "your payment failed, enter your credit card number and PIN to avoid closure",
 "verify your identity now or your account will be permanently closed {url}",
 "you have won a lottery, submit your personal details to receive your reward",
 "your password expires today, sign in to keep access {url}",
 "update your login credentials immediately to prevent suspension {url}",
 "confirm your social security number to unlock your account {url}",
 "unpaid invoice attached, open the link and enter your bank login {url}",
 "your parcel is on hold, pay the delivery fee now at {url}",
 "IT helpdesk: reset your email password within 24 hours {url}",
 "limited time offer, act now and provide your account number {url}",
]
phish_close = ["", " Failure to respond will result in account termination.", " Act now.", " Do not ignore this message.", " This is your last reminder."]
urls = ["http://secure-login-verify.com/account", "http://bank-update.xyz/login", "https://paypa1-security.net/verify", "http://account-confirm.top/signin", "http://192.168.10.5/verify", "http://free-prize-claim.info/win", "http://mail-support@update-center.com/login"]

legit_open = ["Hello team,", "Hi all,", "Dear students,", "Good morning,", "Dear colleagues,", "Hello,", "Reminder:", "Hi,"]
legit_core = [
 "please attend the department meeting on Monday at ten in the conference room.",
 "the class timetable for next semester is attached for your reference.",
 "here is the agenda for tomorrow's project review meeting.",
 "your appointment is confirmed for next Wednesday afternoon.",
 "please review the attached assignment instructions and submit by Friday.",
 "attached is the monthly sales report for your review.",
 "thank you for attending today's training session, the slides are shared.",
 "the library will remain open until six this evening.",
 "the seminar on machine learning will take place in the main auditorium.",
 "please find the class notes attached to this message.",
 "the project deadline has been extended to the end of next week.",
 "lunch will be provided during the workshop on Thursday.",
 "the final exam schedule has been published on the college notice board.",
 "minutes of the last meeting are attached, please send corrections by Tuesday.",
 "our quarterly review is scheduled for the third week of the month.",
 "the lab will be closed on Saturday for maintenance.",
 "congratulations on completing the course, certificates will be distributed on Friday.",
 "please bring your laptop to tomorrow's coding session.",
]
legit_close = ["", " Thanks and regards.", " Let me know if you have questions.", " See you there.", " Best wishes."]

rows = set()
while len([r for r in rows if r[1]=="phishing"]) < 300:
    rows.add((f"{random.choice(phish_open)} {random.choice(phish_core).format(url=random.choice(urls))}{random.choice(phish_close)}".strip(), "phishing"))
while len([r for r in rows if r[1]=="legitimate"]) < 300:
    rows.add((f"{random.choice(legit_open)} {random.choice(legit_core)}{random.choice(legit_close)}".strip(), "legitimate"))
rows = list(rows); random.shuffle(rows)
with open("dataset.csv","w",newline="",encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["text","label"]); w.writerows(rows)
print(len(rows), "rows written")
