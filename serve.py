"""WebSocket entry point: one task per connection, handled by harness.solve."""
import harness
import taskbridge

if __name__ == "__main__":
    taskbridge.run(harness.solve)
