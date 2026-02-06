# Multi-Agent System Workflow Diagram Summary

## System Architecture

**4 Agents**:
1. **Coordinator Agent** - Routes requests and aggregates responses
2. **Inventory Agent** - Manages stock, monitoring, and automatic reordering
3. **Quoting Agent** - Generates quotes with pricing and discounts
4. **Sales Agent** - Processes orders and creates transactions

---

## Agent Tools (Action-Based)

### Coordinator Agent
- `generate_report` - Generate financial status reports
  - Uses: `generate_financial_report` (helper)

### Inventory Agent
- `check_inventory` - Check stock levels and compare against thresholds
  - Uses: `get_stock_level`, `get_all_inventory`, `get_min_stock_level` (helpers + custom)
- `reorder_stock` - Automatically reorder when stock is low
  - Uses: `get_cash_balance`, `create_transaction` (helpers)

### Quoting Agent
- `search_quotes` - Search historical quotes for similar requests
  - Uses: `search_quote_history` (helper)
- `check_availability` - Verify items are in stock before quoting
  - Uses: `get_stock_level` (helper)
- `calculate_quote` - Calculate final quote price with discounts
  - Uses: `calculate_price`, `apply_bulk_discount` (custom tools)

### Sales Agent
- `validate_order` - Validate order items are available in stock
  - Uses: `get_stock_level` (helper)
- `process_order` - Process order, calculate delivery, and create transaction
  - Uses: `get_supplier_delivery_date`, `create_transaction` (helpers)

---

## Workflow

1. **Customer Request** → Coordinator analyzes and routes to appropriate agent
2. **Agent Processing** → Agent uses action tools to interact with database and perform calculations
3. **Response** → Agent returns response to Coordinator
4. **Final Output** → Coordinator sends text response to customer

**Request Types:**
- **Inventory Query** → Inventory Agent (checks stock, auto-reorders if low)
- **Quote Request** → Quoting Agent (searches history, calculates pricing)
- **Order Placement** → Sales Agent (validates stock, processes order)

---

## Helper Functions Used

All 7 required helper functions are utilized within action tools:
- ✅ `create_transaction` (Inventory: reorder_stock, Sales: process_order)
- ✅ `get_all_inventory` (Inventory: check_inventory)
- ✅ `get_stock_level` (Inventory: check_inventory, Quoting: check_availability, Sales: validate_order)
- ✅ `get_supplier_delivery_date` (Sales: process_order)
- ✅ `get_cash_balance` (Inventory: reorder_stock)
- ✅ `generate_financial_report` (Coordinator: generate_report)
- ✅ `search_quote_history` (Quoting: search_quotes)

---

## Custom Tools

3 custom tools used within action tools:
- `get_min_stock_level` - Used in Inventory Agent's `check_inventory`
- `calculate_price` - Used in Quoting Agent's `calculate_quote`
- `apply_bulk_discount` - Used in Quoting Agent's `calculate_quote`

---

## Key Features

- **Action-Based Tools**: Each tool represents a complete business action, not just a database call
- **Automatic Reordering**: Inventory Agent monitors stock and reorders when below threshold
- **Intelligent Quoting**: Uses historical data and applies bulk discounts
- **Transaction-Based**: All inventory changes through transaction records
- **Clear Separation**: Each agent has distinct, non-overlapping responsibilities
