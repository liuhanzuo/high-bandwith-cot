import math

from policy_gradient import FiniteProductPolicy


def required_slot_sensitivities(logits, success):
    policy = FiniteProductPolicy(logits)
    z = sum(probability * float(success(block)) for block, probability in policy.distribution.items())
    if z == 0:
        raise ValueError("slot diagnostics are undefined when Z = 0")
    sensitivities = []
    for slot in range(len(policy.probabilities)):
        sensitivity = 0.0
        for block, probability in policy.distribution.items():
            parent_success = float(success(block))
            if parent_success == 0:
                continue
            alternatives = [
                token for token in range(len(policy.probabilities[slot])) if token != block[slot]
            ]
            if not alternatives:
                continue
            replacement_success = 0.0
            for token in alternatives:
                replaced = block[:slot] + (token,) + block[slot + 1:]
                replacement_success += float(success(replaced))
            replacement_success /= len(alternatives)
            sensitivity += probability * parent_success * (1 - replacement_success)
        sensitivities.append(sensitivity / z)
    return sensitivities


def success_information_by_slot(logits, success):
    policy = FiniteProductPolicy(logits)
    z = sum(probability * float(success(block)) for block, probability in policy.distribution.items())
    if z == 0 or z == 1:
        return [0.0 for _ in policy.probabilities]
    information = []
    for slot, probabilities in enumerate(policy.probabilities):
        slot_information = 0.0
        for token, token_probability in enumerate(probabilities):
            conditional_z = sum(
                probability * float(success(block))
                for block, probability in policy.distribution.items()
                if block[slot] == token
            ) / token_probability
            for outcome_probability, reference in ((conditional_z, z), (1 - conditional_z, 1 - z)):
                if outcome_probability > 0 and reference > 0:
                    slot_information += token_probability * outcome_probability * math.log(
                        outcome_probability / reference
                    )
        information.append(slot_information)
    return information
