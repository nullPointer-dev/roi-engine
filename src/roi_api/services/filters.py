"""The filters every list and aggregate accepts, so any figure can drill down to
the transactions behind it with the same query string.

Dates are local days in the industry's timezone (results store their local day),
so `from=2026-11-01&to=2026-11-30` means November as the industry sees it.
`team` means "has a cost line owned by this team", matching how teams are costed;
`primary_team` is the transaction's own team.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date, timedelta

from fastapi import Query
from sqlalchemy import Select, exists, select

from roi_api.db.tables import CostLineRow, ResultRow


@dataclass(slots=True)
class Filters:
    industry: str | None = None
    journey: str | None = None
    channel: str | None = None
    team: str | None = None
    primary_team: str | None = None
    transaction_type: str | None = None
    outcome: str | None = None
    custom_label: str | None = None
    status: str | None = None
    method: str | None = None
    handling_mode: str | None = None
    modality: str | None = None
    week: date | None = None
    month: str | None = None
    date_from: date | None = None
    date_to: date | None = None
    q: str | None = None
    net_min: float | None = None
    """Net return at least this (inclusive): a band of the money strip."""
    net_max: float | None = None
    """Net return below this (exclusive)."""

    def apply[*Ts](self, query: Select[*Ts]) -> Select[*Ts]:
        query = query.where(ResultRow.is_current)
        for name in (
            "industry",
            "journey",
            "channel",
            "primary_team",
            "transaction_type",
            "outcome",
            "custom_label",
            "status",
            "method",
            "handling_mode",
            "modality",
            "month",
        ):
            value = getattr(self, name)
            if value is not None:
                query = query.where(getattr(ResultRow, name) == value)
        if self.outcome is not None or self.custom_label is not None:
            # Open transactions have no outcome yet; find them with status=open.
            query = query.where(ResultRow.status != "open")
        if self.team is not None:
            query = query.where(
                exists(
                    select(CostLineRow.id).where(
                        CostLineRow.result_id == ResultRow.id, CostLineRow.owner_team == self.team
                    )
                )
            )
        if self.week is not None:
            query = query.where(ResultRow.week == self.week.isoformat())
        if self.date_from is not None:
            query = query.where(ResultRow.day >= self.date_from.isoformat())
        if self.date_to is not None:
            query = query.where(ResultRow.day <= self.date_to.isoformat())
        if self.q:
            query = query.where(ResultRow.transaction_id.startswith(self.q, autoescape=True))
        if self.net_min is not None:
            query = query.where(ResultRow.net_value >= self.net_min)
        if self.net_max is not None:
            query = query.where(ResultRow.net_value < self.net_max)
        return query

    def previous(self) -> Filters | None:
        """The same filters over the window just before this one: the same number of
        whole months when the window is whole months (November against October), the
        same days of the previous month for a month to date, otherwise the same number
        of days."""
        if self.date_from is None or self.date_to is None:
            return None
        out = Filters(**{f.name: getattr(self, f.name) for f in fields(self)})
        out.date_to = self.date_from - timedelta(days=1)
        months = _whole_months(self.date_from, self.date_to)
        if months:
            start = self.date_from
            for _ in range(months):
                start = (start - timedelta(days=1)).replace(day=1)
            out.date_from = start
        elif self.date_from.day == 1 and self.date_to.month == self.date_from.month:
            # Month to date compares with the same days of the month before: 1 to 15
            # December against 1 to 15 November.
            start = (self.date_from - timedelta(days=1)).replace(day=1)
            out.date_from = start
            out.date_to = min(
                start + timedelta(days=self.date_to.day - 1), self.date_from - timedelta(days=1)
            )
        else:
            out.date_from = self.date_from - timedelta(
                days=(self.date_to - self.date_from).days + 1
            )
        return out


def _whole_months(start: date, end: date) -> int:
    """How many whole calendar months [start, end] covers exactly, or 0."""
    if start.day != 1 or (end + timedelta(days=1)).day != 1:
        return 0
    return (end.year - start.year) * 12 + end.month - start.month + 1


def filters(
    industry: str | None = None,
    journey: str | None = None,
    channel: str | None = None,
    team: str | None = Query(None, description="Has a cost line owned by this team."),
    primary_team: str | None = None,
    transaction_type: str | None = None,
    outcome: str | None = None,
    custom_label: str | None = None,
    status: str | None = None,
    method: str | None = None,
    handling_mode: str | None = None,
    modality: str | None = None,
    week: date | None = Query(None, description="The Monday a week starts on."),
    month: str | None = Query(None, description="YYYY-MM"),
    date_from: date | None = Query(None, alias="from"),
    date_to: date | None = Query(None, alias="to"),
    q: str | None = Query(None, description="Transaction id prefix."),
    net_min: float | None = Query(None, description="Net return at least this (inclusive)."),
    net_max: float | None = Query(None, description="Net return below this (exclusive)."),
) -> Filters:
    """FastAPI dependency: the shared filter query parameters."""
    return Filters(
        industry=industry,
        journey=journey,
        channel=channel,
        team=team,
        primary_team=primary_team,
        transaction_type=transaction_type,
        outcome=outcome,
        custom_label=custom_label,
        status=status,
        method=method,
        handling_mode=handling_mode,
        modality=modality,
        week=week,
        month=month,
        date_from=date_from,
        date_to=date_to,
        q=q,
        net_min=net_min,
        net_max=net_max,
    )
