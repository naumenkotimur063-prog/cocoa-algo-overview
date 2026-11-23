"""Read-only replacement for the old diagnostic that placed a real limit order.

Use: python scripts/live_check.py --broker
The former --live option is deliberately no longer accepted.
"""
from server_health import main

if __name__ == '__main__':
    main()
