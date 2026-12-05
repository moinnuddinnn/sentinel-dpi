permit (
    principal is Institution,
    action == Action::"disburse",
    resource == Resource::"benefit"
) when {
    context.credential && context.trusted && context.strong &&
    context.active && context.bound && context.withinLimits &&
    context.policyCurrent
};
