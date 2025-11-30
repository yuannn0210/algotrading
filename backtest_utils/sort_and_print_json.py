import json

def filter_backtest_results(
    json_file,
    min_sharpe,
    min_drawdown,
    min_trade_per_interval
):
    """
    Load backtests, filter by conditions,
    then sort: Sharpe (desc), Max Drawdown (less negative first), Trade Per Interval (desc),
    and RETURN results instead of printing.
    """

    # Load JSON
    with open(json_file) as f:
        data = json.load(f)
    backtests = data['backtests']

    # Filter
    matching = [
        bt for bt in backtests
        if bt['Sharpe Ratio'] >= min_sharpe
        and bt['Max Drawdown'] >= min_drawdown
        and bt['Trade Per Interval'] >= min_trade_per_interval
    ]

    # Sort: Sharpe desc, Max Drawdown desc (less negative first), Trade Per Interval desc
    matching_sorted = sorted(
        matching,
        key=lambda bt: (
            -bt['Sharpe Ratio'],
            -bt['Max Drawdown'],
            -bt['Trade Per Interval']
        )
    )

    return matching_sorted


def filter_forward_test_results(
    json_file,
    min_sharpe,
    min_drawdown,
    min_trade_per_interval
):
    """
    Load forward tests, filter by conditions,
    then sort: Sharpe (desc), Max Drawdown (less negative first), Trade Per Interval (desc),
    and RETURN results instead of printing.
    """

    # Load JSON
    with open(json_file) as f:
        data = json.load(f)
    forward_tests = data['forward_tests']

    # Filter
    matching = [
        ft for ft in forward_tests
        if ft['Sharpe Ratio'] >= min_sharpe
        and ft['Max Drawdown'] >= min_drawdown
        and ft['Trade Per Interval'] >= min_trade_per_interval
    ]

    # Sort: Sharpe desc, Max Drawdown desc (less negative first), Trade Per Interval desc
    matching_sorted = sorted(
        matching,
        key=lambda ft: (
            -ft['Sharpe Ratio'],
            -ft['Max Drawdown'],
            -ft['Trade Per Interval']
        )
    )

    return matching_sorted
