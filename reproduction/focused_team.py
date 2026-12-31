"""Keep node-localization instructions out of the scenario classifier."""
from collaboration import MODES, Mode, Team
from experts import GUIDES, ROLES

FOCUSED = {**MODES, "no_notes": Mode(), "with_negative": Mode(), "no_numbers": Mode()}


class FocusedTeam(Team):
    def __init__(self, engine, library, mode, record, sequence, variant):
        super().__init__(engine, library, mode, record, sequence)
        self.variant = variant

    def context(self, role, key, tool, arg):
        if role != "analyst" or not self.mode.private:
            return super().context(role, key, tool, arg)
        view = self.private[role]
        extra = view.use(tool, arg)
        if arg is not True and self.variant != "with_negative":
            extra = ""
        if self.variant == "no_notes":
            notes, count = "", 0
        else:
            instructions, count = view.context(key)
            notes = instructions.removeprefix(GUIDES[role])
        return "你是网络运维" + ROLES[role] + "。" + notes + extra, count

    def analyze(self, report, turn):
        if self.variant == "no_numbers":
            report = dict(report, window_check=False)
        return super().analyze(report, turn)
