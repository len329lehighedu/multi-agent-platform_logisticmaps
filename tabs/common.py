"""Shared helpers for the tabs: error display and storage of the last result."""
from module_theme import status_div, ok, error


def show_status(widget, message, is_error=False):
    """Write a message into a status Div, styled as error or ok."""
    widget.text = error(message) if is_error else ok(message)


def guarded(widget, func):
    """Run func; on ValueError show the message in widget; never raise."""
    try:
        result = func()
    except ValueError as exc:
        show_status(widget, str(exc), is_error=True)
        return None
    except Exception as exc:  # noqa: BLE001 - surface any failure instead of crashing
        show_status(widget, f"Computation failed: {exc}", is_error=True)
        return None
    show_status(widget, "Done.")
    return result


def new_status():
    """Create an empty status Div for a tab."""
    return status_div("")
