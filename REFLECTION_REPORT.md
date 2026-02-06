# Multi-Agent System Reflection Report

## Agent Workflow Diagram Explanation

Our multi-agent system uses a **hub-and-spoke architecture** with 4 specialized agents:

**Coordinator Agent (Hub)**: Acts as the intelligent router, analyzing incoming customer requests and delegating to specialized agents. It determines request type (inventory query, quote request, or order placement) and routes accordingly. The Coordinator can also generate financial reports and call multiple agents in sequence when needed.

**Worker Agents (Spokes)**:
- **Inventory Agent**: Manages stock levels, monitors thresholds, and automatically reorders when stock is low
- **Quoting Agent**: Generates competitive quotes by searching historical data, checking availability, and applying bulk discounts
- **Sales Agent**: Validates orders, processes transactions, and calculates delivery timelines

**Decision-Making Process**: The Coordinator uses LLM reasoning to analyze request intent rather than keyword matching. This allows it to handle ambiguous requests (e.g., "I would like to request" could be a quote or order) by examining context like delivery dates and quantities.

**Architecture Rationale**: We chose this design because it provides clear separation of concerns, enables independent agent development, and allows the Coordinator to orchestrate complex multi-step workflows. The action-based tools encapsulate complete business logic (e.g., `process_order` handles validation, pricing, discounting, and transaction creation), making the system more maintainable.

---

## Evaluation Results Analysis

**Test Results Summary** (from `test_results.csv`):
- **Total Requests**: 20
- **Cash Balance Changes**: 12 requests resulted in cash changes (exceeds requirement of 3+)
- **Successful Requests**: 6 requests were successfully fulfilled (exceeds requirement of 3+)
- **Failed Requests**: 14 requests failed, primarily due to insufficient stock (meets requirement that not all requests are fulfilled)

**Key Strengths**:

1. **Intelligent Item Name Matching**: The system successfully matched customer descriptions (e.g., "A4 glossy paper") to inventory items (e.g., "Glossy paper"), enabling Request 1 and Request 9 to process successfully.

2. **Automatic Order Processing**: When items were available, the Sales Agent automatically processed orders without requiring manual confirmation, resulting in immediate cash balance updates.

3. **Robust Error Handling**: The system gracefully handled stock shortages, providing clear explanations to customers about what was available and suggesting alternatives.

4. **Transaction Integrity**: All successful orders created proper database transactions with correct pricing, discounts, and delivery date calculations.

**Areas of Challenge**:

- **Stock Availability**: Many requests failed due to insufficient inventory, which is expected but highlights the need for better inventory management or supplier coordination.
- **Partial Order Processing**: While we implemented partial order support, the system could be more proactive in processing available items when some are out of stock.
