# Rule-based AI: decide on an employee's leave request using hand-written rules.
#
# The programmer writes every rule (e.g. "more than 5 days needs a manager").
# The program makes decisions but never learns from data — compare with
# salary_prediction.py, where the model learned its rule from examples.


# Evaluate a leave request.
# leave_balance:  how many leave days the employee has left
# requested_days: how many days they are asking for
# Rules are checked top to bottom and the first match returns the decision,
# so their order matters.
def evaluate_leave_request(leave_balance, requested_days):

    # Rule 1: zero or negative days isn't a real request.
    if requested_days <= 0:
        return "Invalid request"

    # Rule 2: can't take more days than are left in the balance.
    # Checked before Rule 3 so that e.g. (2, 7) is rejected, not sent to a manager.
    if requested_days > leave_balance:
        return "Rejected: Insufficient leave balance"

    # Rule 3: long requests (more than 5 days) need a manager's sign-off.
    elif requested_days > 5:
        return "Manager approval required"

    # Rule 4: anything else (1–5 days, within balance) is approved automatically.
    else:
        return "Approved"


# 15 days left, asking for 3:
# Rule 1: 3 <= 0? No.  Rule 2: 3 > 15? No.  Rule 3: 3 > 5? No.  -> Approved
result = evaluate_leave_request(15, 3)

# Output: Approved
print(result)
