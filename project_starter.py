import pandas as pd
import numpy as np
import os
import time
import re
import asyncio
import dotenv
import ast
from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Union, Optional
from sqlalchemy import create_engine, Engine
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from openai import AsyncOpenAI

# Create an SQLite database
db_engine = create_engine("sqlite:///munder_difflin.db")

# List containing the different kinds of papers 
paper_supplies = [
    # Paper Types (priced per sheet unless specified)
    {"item_name": "A4 paper",                         "category": "paper",        "unit_price": 0.05},
    {"item_name": "Letter-sized paper",              "category": "paper",        "unit_price": 0.06},
    {"item_name": "Cardstock",                        "category": "paper",        "unit_price": 0.15},
    {"item_name": "Colored paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Glossy paper",                     "category": "paper",        "unit_price": 0.20},
    {"item_name": "Matte paper",                      "category": "paper",        "unit_price": 0.18},
    {"item_name": "Recycled paper",                   "category": "paper",        "unit_price": 0.08},
    {"item_name": "Eco-friendly paper",               "category": "paper",        "unit_price": 0.12},
    {"item_name": "Poster paper",                     "category": "paper",        "unit_price": 0.25},
    {"item_name": "Banner paper",                     "category": "paper",        "unit_price": 0.30},
    {"item_name": "Kraft paper",                      "category": "paper",        "unit_price": 0.10},
    {"item_name": "Construction paper",               "category": "paper",        "unit_price": 0.07},
    {"item_name": "Wrapping paper",                   "category": "paper",        "unit_price": 0.15},
    {"item_name": "Glitter paper",                    "category": "paper",        "unit_price": 0.22},
    {"item_name": "Decorative paper",                 "category": "paper",        "unit_price": 0.18},
    {"item_name": "Letterhead paper",                 "category": "paper",        "unit_price": 0.12},
    {"item_name": "Legal-size paper",                 "category": "paper",        "unit_price": 0.08},
    {"item_name": "Crepe paper",                      "category": "paper",        "unit_price": 0.05},
    {"item_name": "Photo paper",                      "category": "paper",        "unit_price": 0.25},
    {"item_name": "Uncoated paper",                   "category": "paper",        "unit_price": 0.06},
    {"item_name": "Butcher paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Heavyweight paper",                "category": "paper",        "unit_price": 0.20},
    {"item_name": "Standard copy paper",              "category": "paper",        "unit_price": 0.04},
    {"item_name": "Bright-colored paper",             "category": "paper",        "unit_price": 0.12},
    {"item_name": "Patterned paper",                  "category": "paper",        "unit_price": 0.15},

    # Product Types (priced per unit)
    {"item_name": "Paper plates",                     "category": "product",      "unit_price": 0.10},  # per plate
    {"item_name": "Paper cups",                       "category": "product",      "unit_price": 0.08},  # per cup
    {"item_name": "Paper napkins",                    "category": "product",      "unit_price": 0.02},  # per napkin
    {"item_name": "Disposable cups",                  "category": "product",      "unit_price": 0.10},  # per cup
    {"item_name": "Table covers",                     "category": "product",      "unit_price": 1.50},  # per cover
    {"item_name": "Envelopes",                        "category": "product",      "unit_price": 0.05},  # per envelope
    {"item_name": "Sticky notes",                     "category": "product",      "unit_price": 0.03},  # per sheet
    {"item_name": "Notepads",                         "category": "product",      "unit_price": 2.00},  # per pad
    {"item_name": "Invitation cards",                 "category": "product",      "unit_price": 0.50},  # per card
    {"item_name": "Flyers",                           "category": "product",      "unit_price": 0.15},  # per flyer
    {"item_name": "Party streamers",                  "category": "product",      "unit_price": 0.05},  # per roll
    {"item_name": "Decorative adhesive tape (washi tape)", "category": "product", "unit_price": 0.20},  # per roll
    {"item_name": "Paper party bags",                 "category": "product",      "unit_price": 0.25},  # per bag
    {"item_name": "Name tags with lanyards",          "category": "product",      "unit_price": 0.75},  # per tag
    {"item_name": "Presentation folders",             "category": "product",      "unit_price": 0.50},  # per folder

    # Large-format items (priced per unit)
    {"item_name": "Large poster paper (24x36 inches)", "category": "large_format", "unit_price": 1.00},
    {"item_name": "Rolls of banner paper (36-inch width)", "category": "large_format", "unit_price": 2.50},

    # Specialty papers
    {"item_name": "100 lb cover stock",               "category": "specialty",    "unit_price": 0.50},
    {"item_name": "80 lb text paper",                 "category": "specialty",    "unit_price": 0.40},
    {"item_name": "250 gsm cardstock",                "category": "specialty",    "unit_price": 0.30},
    {"item_name": "220 gsm poster paper",             "category": "specialty",    "unit_price": 0.35},
]

# Given below are some utility functions you can use to implement your multi-agent system
# NOTE: We use this function to generate a sample inventory for running our agentic system
def generate_sample_inventory(paper_supplies: list, coverage: float = 0.4, seed: int = 137) -> pd.DataFrame:
    """
    Generate inventory for exactly a specified percentage of items from the full paper supply list.

    This function randomly selects exactly `coverage` × N items from the `paper_supplies` list,
    and assigns each selected item:
    - a random stock quantity between 200 and 800,
    - a minimum stock level between 50 and 150.

    The random seed ensures reproducibility of selection and stock levels.

    Args:
        paper_supplies (list): A list of dictionaries, each representing a paper item with
                               keys 'item_name', 'category', and 'unit_price'.
        coverage (float, optional): Fraction of items to include in the inventory (default is 0.4, or 40%).
        seed (int, optional): Random seed for reproducibility (default is 137).

    Returns:
        pd.DataFrame: A DataFrame with the selected items and assigned inventory values, including:
                      - item_name
                      - category
                      - unit_price
                      - current_stock
                      - min_stock_level
    """
    # Ensure reproducible random output
    np.random.seed(seed)

    # Calculate number of items to include based on coverage
    num_items = int(len(paper_supplies) * coverage)

    # Randomly select item indices without replacement
    selected_indices = np.random.choice(
        range(len(paper_supplies)),
        size=num_items,
        replace=False
    )

    # Extract selected items from paper_supplies list
    selected_items = [paper_supplies[i] for i in selected_indices]

    # Construct inventory records
    inventory = []
    for item in selected_items:
        inventory.append({
            "item_name": item["item_name"],
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": np.random.randint(200, 800),  # Realistic stock range
            "min_stock_level": np.random.randint(50, 150)  # Reasonable threshold for reordering
        })

    # Return inventory as a pandas DataFrame
    return pd.DataFrame(inventory)

# NOTE: this function is used to initialize the database with the required tables and initial records. It uses the above generate_sample_inventory function to generate a sample inventory.
def init_database(db_engine: Engine, seed: int = 137) -> Engine:    
    """
    Set up the Munder Difflin database with all required tables and initial records.

    This function performs the following tasks:
    - Creates the 'transactions' table for logging stock orders and sales
    - Loads customer inquiries from 'quote_requests.csv' into a 'quote_requests' table
    - Loads previous quotes from 'quotes.csv' into a 'quotes' table, extracting useful metadata
    - Generates a random subset of paper inventory using `generate_sample_inventory`
    - Inserts initial financial records including available cash and starting stock levels

    Args:
        db_engine (Engine): A SQLAlchemy engine connected to the SQLite database.
        seed (int, optional): A random seed used to control reproducibility of inventory stock levels.
                              Default is 137.

    Returns:
        Engine: The same SQLAlchemy engine, after initializing all necessary tables and records.

    Raises:
        Exception: If an error occurs during setup, the exception is printed and raised.
    """
    try:
        # ----------------------------
        # 1. Create an empty 'transactions' table schema
        # ----------------------------
        transactions_schema = pd.DataFrame({
            "id": [],
            "item_name": [],
            "transaction_type": [],  # 'stock_orders' or 'sales'
            "units": [],             # Quantity involved
            "price": [],             # Total price for the transaction
            "transaction_date": [],  # ISO-formatted date
        })
        transactions_schema.to_sql("transactions", db_engine, if_exists="replace", index=False)

        # Set a consistent starting date
        initial_date = datetime(2025, 1, 1).isoformat()

        # ----------------------------
        # 2. Load and initialize 'quote_requests' table
        # ----------------------------
        quote_requests_df = pd.read_csv("quote_requests.csv")
        quote_requests_df["id"] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql("quote_requests", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 3. Load and transform 'quotes' table
        # ----------------------------
        quotes_df = pd.read_csv("quotes.csv")
        quotes_df["request_id"] = range(1, len(quotes_df) + 1)
        quotes_df["order_date"] = initial_date

        # Unpack metadata fields (job_type, order_size, event_type) if present
        if "request_metadata" in quotes_df.columns:
            quotes_df["request_metadata"] = quotes_df["request_metadata"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            quotes_df["job_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("job_type", ""))
            quotes_df["order_size"] = quotes_df["request_metadata"].apply(lambda x: x.get("order_size", ""))
            quotes_df["event_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("event_type", ""))

        # Retain only relevant columns
        quotes_df = quotes_df[[
            "request_id",
            "total_amount",
            "quote_explanation",
            "order_date",
            "job_type",
            "order_size",
            "event_type"
        ]]
        quotes_df.to_sql("quotes", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 4. Generate inventory and seed stock
        # ----------------------------
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)

        # Seed initial transactions
        initial_transactions = []

        # Add a starting cash balance via a dummy sales transaction
        initial_transactions.append({
            "item_name": None,
            "transaction_type": "sales",
            "units": None,
            "price": 50000.0,
            "transaction_date": initial_date,
        })

        # Add one stock order transaction per inventory item
        for _, item in inventory_df.iterrows():
            initial_transactions.append({
                "item_name": item["item_name"],
                "transaction_type": "stock_orders",
                "units": item["current_stock"],
                "price": item["current_stock"] * item["unit_price"],
                "transaction_date": initial_date,
            })

        # Commit transactions to database
        pd.DataFrame(initial_transactions).to_sql("transactions", db_engine, if_exists="append", index=False)

        # Save the inventory reference table
        inventory_df.to_sql("inventory", db_engine, if_exists="replace", index=False)

        return db_engine

    except Exception as e:
        print(f"Error initializing database: {e}")
        raise

# NOTE: this function is used to create a transaction record in the database. It is used to record stock orders and sales.
def create_transaction(
    item_name: str,
    transaction_type: str,
    quantity: int,
    price: float,
    date: Union[str, datetime],
) -> int:
    """
    This function records a transaction of type 'stock_orders' or 'sales' with a specified
    item name, quantity, total price, and transaction date into the 'transactions' table of the database.

    Args:
        item_name (str): The name of the item involved in the transaction.
        transaction_type (str): Either 'stock_orders' or 'sales'.
        quantity (int): Number of units involved in the transaction.
        price (float): Total price of the transaction.
        date (str or datetime): Date of the transaction in ISO 8601 format.

    Returns:
        int: The ID of the newly inserted transaction.

    Raises:
        ValueError: If `transaction_type` is not 'stock_orders' or 'sales'.
        Exception: For other database or execution errors.
    """
    try:
        # Convert datetime to ISO string if necessary
        date_str = date.isoformat() if isinstance(date, datetime) else date

        # Validate transaction type
        if transaction_type not in {"stock_orders", "sales"}:
            raise ValueError("Transaction type must be 'stock_orders' or 'sales'")

        # Prepare transaction record as a single-row DataFrame
        transaction = pd.DataFrame([{
            "item_name": item_name,
            "transaction_type": transaction_type,
            "units": quantity,
            "price": price,
            "transaction_date": date_str,
        }])

        # Insert the record into the database
        transaction.to_sql("transactions", db_engine, if_exists="append", index=False)

        # Fetch and return the ID of the inserted row
        result = pd.read_sql("SELECT last_insert_rowid() as id", db_engine)
        return int(result.iloc[0]["id"])

    except Exception as e:
        print(f"Error creating transaction: {e}")
        raise

# NOTE: this function is used to get a snapshot of available inventory as of a specific date. It is used to reflect on the inventory level and the stock levels of the items.
def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    """
    Retrieve a snapshot of available inventory as of a specific date.

    This function calculates the net quantity of each item by summing 
    all stock orders and subtracting all sales up to and including the given date.

    Only items with positive stock are included in the result.

    Args:
        as_of_date (str): ISO-formatted date string (YYYY-MM-DD) representing the inventory cutoff.

    Returns:
        Dict[str, int]: A dictionary mapping item names to their current stock levels.
    """
    # SQL query to compute stock levels per item as of the given date
    query = """
        SELECT
            item_name,
            SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END) as stock
        FROM transactions
        WHERE item_name IS NOT NULL
        AND transaction_date <= :as_of_date
        GROUP BY item_name
        HAVING stock > 0
    """

    # Execute the query with the date parameter
    result = pd.read_sql(query, db_engine, params={"as_of_date": as_of_date})

    # Convert the result into a dictionary {item_name: stock}
    return dict(zip(result["item_name"], result["stock"]))

# NOTE: this function gets the stock level of a specific item as of a given date.
def get_stock_level(item_name: str, as_of_date: Union[str, datetime]) -> pd.DataFrame:
    """
    Retrieve the stock level of a specific item as of a given date.

    This function calculates the net stock by summing all 'stock_orders' and 
    subtracting all 'sales' transactions for the specified item up to the given date.

    Args:
        item_name (str): The name of the item to look up.
        as_of_date (str or datetime): The cutoff date (inclusive) for calculating stock.

    Returns:
        pd.DataFrame: A single-row DataFrame with columns 'item_name' and 'current_stock'.
    """
    # Convert date to ISO string format if it's a datetime object
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # SQL query to compute net stock level for the item
    stock_query = """
        SELECT
            item_name,
            COALESCE(SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END), 0) AS current_stock
        FROM transactions
        WHERE item_name = :item_name
        AND transaction_date <= :as_of_date
    """

    # Execute query and return result as a DataFrame
    return pd.read_sql(
        stock_query,
        db_engine,
        params={"item_name": item_name, "as_of_date": as_of_date},
    )

# NOTE: this function estimates the supplier delivery date based on the requested order quantity and a starting date.
def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """
    Estimate the supplier delivery date based on the requested order quantity and a starting date.

    Delivery lead time increases with order size:
        - ≤10 units: same day
        - 11–100 units: 1 day
        - 101–1000 units: 4 days
        - >1000 units: 7 days

    Args:
        input_date_str (str): The starting date in ISO format (YYYY-MM-DD).
        quantity (int): The number of units in the order.

    Returns:
        str: Estimated delivery date in ISO format (YYYY-MM-DD).
    """
    # Debug log (comment out in production if needed)
    print(f"FUNC (get_supplier_delivery_date): Calculating for qty {quantity} from date string '{input_date_str}'")

    # Attempt to parse the input date
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split("T")[0])
    except (ValueError, TypeError):
        # Fallback to current date on format error
        print(f"WARN (get_supplier_delivery_date): Invalid date format '{input_date_str}', using today as base.")
        input_date_dt = datetime.now()

    # Determine delivery delay based on quantity
    if quantity <= 10:
        days = 0
    elif quantity <= 100:
        days = 1
    elif quantity <= 1000:
        days = 4
    else:
        days = 7

    # Add delivery days to the starting date
    delivery_date_dt = input_date_dt + timedelta(days=days)

    # Return formatted delivery date
    return delivery_date_dt.strftime("%Y-%m-%d")

# NOTE: this function calculates the current cash balance as of a specified date.
def get_cash_balance(as_of_date: Union[str, datetime]) -> float:
    """
    Calculate the current cash balance as of a specified date.

    The balance is computed by subtracting total stock purchase costs ('stock_orders')
    from total revenue ('sales') recorded in the transactions table up to the given date.

    Args:
        as_of_date (str or datetime): The cutoff date (inclusive) in ISO format or as a datetime object.

    Returns:
        float: Net cash balance as of the given date. Returns 0.0 if no transactions exist or an error occurs.
    """
    try:
        # Convert date to ISO format if it's a datetime object
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()

        # Query all transactions on or before the specified date
        transactions = pd.read_sql(
            "SELECT * FROM transactions WHERE transaction_date <= :as_of_date",
            db_engine,
            params={"as_of_date": as_of_date},
        )

        # Compute the difference between sales and stock purchases
        if not transactions.empty:
            total_sales = transactions.loc[transactions["transaction_type"] == "sales", "price"].sum()
            total_purchases = transactions.loc[transactions["transaction_type"] == "stock_orders", "price"].sum()
            return float(total_sales - total_purchases)

        return 0.0

    except Exception as e:
        print(f"Error getting cash balance: {e}")
        return 0.0


# NOTE: this function generates a complete financial report for the company as of a specific date.
def generate_financial_report(as_of_date: Union[str, datetime]) -> Dict:
    """
    Generate a complete financial report for the company as of a specific date.

    This includes:
    - Cash balance
    - Inventory valuation
    - Combined asset total
    - Itemized inventory breakdown
    - Top 5 best-selling products

    Args:
        as_of_date (str or datetime): The date (inclusive) for which to generate the report.

    Returns:
        Dict: A dictionary containing the financial report fields:
            - 'as_of_date': The date of the report
            - 'cash_balance': Total cash available
            - 'inventory_value': Total value of inventory
            - 'total_assets': Combined cash and inventory value
            - 'inventory_summary': List of items with stock and valuation details
            - 'top_selling_products': List of top 5 products by revenue
    """
    # Normalize date input
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # Get current cash balance
    cash = get_cash_balance(as_of_date)

    # Get current inventory snapshot
    inventory_df = pd.read_sql("SELECT * FROM inventory", db_engine)
    inventory_value = 0.0
    inventory_summary = []

    # Compute total inventory value and summary by item
    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item["item_name"], as_of_date)
        stock = stock_info["current_stock"].iloc[0]
        item_value = stock * item["unit_price"]
        inventory_value += item_value

        inventory_summary.append({
            "item_name": item["item_name"],
            "stock": stock,
            "unit_price": item["unit_price"],
            "value": item_value,
        })

    # Identify top-selling products by revenue
    top_sales_query = """
        SELECT item_name, SUM(units) as total_units, SUM(price) as total_revenue
        FROM transactions
        WHERE transaction_type = 'sales' AND transaction_date <= :date
        GROUP BY item_name
        ORDER BY total_revenue DESC
        LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine, params={"date": as_of_date})
    top_selling_products = top_sales.to_dict(orient="records")

    return {
        "as_of_date": as_of_date,
        "cash_balance": cash,
        "inventory_value": inventory_value,
        "total_assets": cash + inventory_value,
        "inventory_summary": inventory_summary,
        "top_selling_products": top_selling_products,
    }


# NOTE: this function searches the quote history for a list of search terms.
def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    """
    Retrieve a list of historical quotes that match any of the provided search terms.

    The function searches both the original customer request (from `quote_requests`) and
    the explanation for the quote (from `quotes`) for each keyword. Results are sorted by
    most recent order date and limited by the `limit` parameter.

    Args:
        search_terms (List[str]): List of terms to match against customer requests and explanations.
        limit (int, optional): Maximum number of quote records to return. Default is 5.

    Returns:
        List[Dict]: A list of matching quotes, each represented as a dictionary with fields:
            - original_request
            - total_amount
            - quote_explanation
            - job_type
            - order_size
            - event_type
            - order_date
    """
    conditions = []
    params = {}

    # Build SQL WHERE clause using LIKE filters for each search term
    for i, term in enumerate(search_terms):
        param_name = f"term_{i}"
        conditions.append(
            f"(LOWER(qr.response) LIKE :{param_name} OR "
            f"LOWER(q.quote_explanation) LIKE :{param_name})"
        )
        params[param_name] = f"%{term.lower()}%"

    # Combine conditions; fallback to always-true if no terms provided
    where_clause = " AND ".join(conditions) if conditions else "1=1"

    # Final SQL query to join quotes with quote_requests
    query = f"""
        SELECT
            qr.response AS original_request,
            q.total_amount,
            q.quote_explanation,
            q.job_type,
            q.order_size,
            q.event_type,
            q.order_date
        FROM quotes q
        JOIN quote_requests qr ON q.request_id = qr.id
        WHERE {where_clause}
        ORDER BY q.order_date DESC
        LIMIT {limit}
    """

    # Execute parameterized query
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]

########################
########################
########################
# YOUR MULTI AGENT STARTS HERE
########################
########################
########################

# Set up and load your env parameters and instantiate your model.
dotenv.load_dotenv()
api_key = os.getenv("UDACITY_OPENAI_API_KEY")
if not api_key:
    raise ValueError("UDACITY_OPENAI_API_KEY not found in environment. Please check your .env file.")

# Set environment variables for custom base URL (pydantic-ai reads these)
# Must be set BEFORE creating the model
os.environ["OPENAI_BASE_URL"] = "https://openai.vocareum.com/v1"
os.environ["OPENAI_API_KEY"] = api_key

# Create model with custom base URL via environment variables
model = OpenAIChatModel("gpt-4")

"""Set up tools for your agents to use, these should be methods that combine the database functions above
 and apply criteria to them to ensure that the flow of the system is correct."""

# Custom helper tools
def get_min_stock_level(item_name: str) -> int:
    """Get the minimum stock level threshold for an item from the inventory table."""
    query = "SELECT min_stock_level FROM inventory WHERE item_name = :item_name"
    result = pd.read_sql(query, db_engine, params={"item_name": item_name})
    if not result.empty:
        return int(result.iloc[0]["min_stock_level"])
    return 0

def calculate_price(item_name: str, quantity: int, as_of_date: str) -> float:
    """Calculate base price for an item (unit_price × quantity)."""
    query = "SELECT unit_price FROM inventory WHERE item_name = :item_name"
    result = pd.read_sql(query, db_engine, params={"item_name": item_name})
    if not result.empty:
        unit_price = float(result.iloc[0]["unit_price"])
        return unit_price * quantity
    return 0.0

def apply_bulk_discount(base_price: float, total_quantity: int) -> float:
    """Apply tiered bulk discount based on quantity.
    - 0-100 units: no discount
    - 101-1000 units: 10% discount
    - 1001-5000 units: 15% discount
    - 5000+ units: 20% discount
    """
    if total_quantity > 5000:
        discount = 0.20
    elif total_quantity > 1000:
        discount = 0.15
    elif total_quantity > 100:
        discount = 0.10
    else:
        discount = 0.0
    return base_price * (1 - discount)

# Action-based tools for Inventory Agent
def check_inventory(item_name: Optional[str] = None, as_of_date: str = None) -> str:
    """Check inventory levels. If item_name provided, checks specific item. Otherwise checks all items.
    Also compares against min_stock_level to identify items needing reorder."""
    if as_of_date is None:
        as_of_date = datetime.now().strftime("%Y-%m-%d")
    
    if item_name:
        # Check specific item
        stock_df = get_stock_level(item_name, as_of_date)
        current_stock = int(stock_df["current_stock"].iloc[0]) if not stock_df.empty else 0
        min_stock = get_min_stock_level(item_name)
        
        status = f"Item: {item_name}\nCurrent Stock: {current_stock}\nMin Stock Level: {min_stock}\n"
        if current_stock < min_stock:
            status += f"⚠️ LOW STOCK - Needs reorder (below threshold by {min_stock - current_stock} units)"
        else:
            status += "✓ Stock level is adequate"
        return status
    else:
        # Check all items
        all_inventory = get_all_inventory(as_of_date)
        inventory_df = pd.read_sql("SELECT item_name, min_stock_level FROM inventory", db_engine)
        
        result = []
        low_stock_items = []
        
        for _, row in inventory_df.iterrows():
            item = row["item_name"]
            min_stock = int(row["min_stock_level"])
            current_stock = all_inventory.get(item, 0)
            
            result.append(f"{item}: {current_stock} units (min: {min_stock})")
            if current_stock < min_stock:
                low_stock_items.append((item, current_stock, min_stock))
        
        status = "Complete Inventory Status:\n" + "\n".join(result)
        if low_stock_items:
            status += "\n\n⚠️ LOW STOCK ITEMS NEEDING REORDER:\n"
            for item, current, min_level in low_stock_items:
                status += f"- {item}: {current} units (needs {min_level - current} more to reach threshold)\n"
        
        return status

def reorder_stock(item_name: str, quantity: int, as_of_date: str = None) -> str:
    """Automatically reorder stock if cash is sufficient. Checks cash balance and creates stock order transaction."""
    if as_of_date is None:
        as_of_date = datetime.now().strftime("%Y-%m-%d")
    
    # Get cash balance
    cash = get_cash_balance(as_of_date)
    
    # Calculate cost
    unit_price = pd.read_sql(
        "SELECT unit_price FROM inventory WHERE item_name = :item_name",
        db_engine,
        params={"item_name": item_name}
    ).iloc[0]["unit_price"]
    total_cost = unit_price * quantity
    
    if cash < total_cost:
        return f"Insufficient funds. Need ${total_cost:.2f}, but only have ${cash:.2f}"
    
    # Create stock order transaction
    create_transaction(item_name, "stock_orders", quantity, total_cost, as_of_date)
    return f"Successfully reordered {quantity} units of {item_name} for ${total_cost:.2f}. Remaining cash: ${cash - total_cost:.2f}"

# Action-based tools for Quoting Agent
def search_quotes(search_terms: List[str], limit: int = 5) -> str:
    """Search historical quotes for similar requests."""
    quotes = search_quote_history(search_terms, limit)
    if not quotes:
        return "No similar historical quotes found."
    
    result = f"Found {len(quotes)} similar historical quotes:\n\n"
    for i, quote in enumerate(quotes, 1):
        result += f"{i}. Request: {quote.get('original_request', 'N/A')[:100]}...\n"
        result += f"   Amount: ${quote.get('total_amount', 0)}\n"
        result += f"   Explanation: {quote.get('quote_explanation', 'N/A')[:150]}...\n\n"
    return result

def check_availability(items: Dict[str, int], as_of_date: str = None) -> str:
    """Check if items are available in stock. Automatically matches customer item names to inventory item names."""
    if as_of_date is None:
        as_of_date = datetime.now().strftime("%Y-%m-%d")
    
    results = []
    all_available = True
    
    for requested_name, quantity in items.items():
        # Try to find matching inventory item name
        matched_name = find_matching_item_name(requested_name)
        if matched_name is None:
            results.append(f"✗ {requested_name}: Item not found in inventory")
            all_available = False
            continue
        
        stock_df = get_stock_level(matched_name, as_of_date)
        current_stock = int(stock_df["current_stock"].iloc[0]) if not stock_df.empty else 0
        
        if current_stock >= quantity:
            results.append(f"✓ {requested_name} (matched to '{matched_name}'): {current_stock} available (need {quantity})")
        else:
            results.append(f"✗ {requested_name} (matched to '{matched_name}'): Only {current_stock} available (need {quantity})")
            all_available = False
    
    status = "\n".join(results)
    if all_available:
        status += "\n\n✓ All items are available in sufficient quantities"
    else:
        status += "\n\n⚠️ Some items are not available in sufficient quantities"
    
    return status

def calculate_quote(items: Dict[str, int], as_of_date: str = None) -> str:
    """Calculate final quote price with bulk discounts applied. Automatically matches customer item names to inventory item names."""
    if as_of_date is None:
        as_of_date = datetime.now().strftime("%Y-%m-%d")
    
    total_quantity = sum(items.values())
    item_breakdown = []
    total_base_price = 0.0
    matched_items = {}
    
    for requested_name, quantity in items.items():
        # Try to find matching inventory item name
        matched_name = find_matching_item_name(requested_name)
        if matched_name is None:
            item_breakdown.append(f"  - {requested_name}: Item not found in inventory - cannot price")
            continue
        
        matched_items[requested_name] = matched_name
        base_price = calculate_price(matched_name, quantity, as_of_date)
        total_base_price += base_price
        item_breakdown.append(f"  - {requested_name} (matched to '{matched_name}'): {quantity} units × ${base_price/quantity:.2f} = ${base_price:.2f}")
    
    # Apply bulk discount
    final_price = apply_bulk_discount(total_base_price, total_quantity)
    discount_amount = total_base_price - final_price
    discount_percent = (discount_amount / total_base_price * 100) if total_base_price > 0 else 0
    
    quote = "Quote Breakdown:\n" + "\n".join(item_breakdown)
    quote += f"\n\nSubtotal: ${total_base_price:.2f}"
    if discount_amount > 0:
        quote += f"\nBulk Discount ({discount_percent:.1f}%): -${discount_amount:.2f}"
    quote += f"\n\nTOTAL: ${final_price:.2f}"
    
    return quote

# Action-based tools for Sales Agent
def validate_order(items: Dict[str, int], as_of_date: str = None) -> str:
    """Validate that all order items are available in stock. Automatically matches customer item names to inventory item names."""
    if as_of_date is None:
        as_of_date = datetime.now().strftime("%Y-%m-%d")
    
    validation_results = []
    all_valid = True
    
    for requested_name, quantity in items.items():
        # Try to find matching inventory item name
        matched_name = find_matching_item_name(requested_name)
        if matched_name is None:
            validation_results.append(f"✗ {requested_name}: Item not found in inventory")
            all_valid = False
            continue
        
        stock_df = get_stock_level(matched_name, as_of_date)
        current_stock = int(stock_df["current_stock"].iloc[0]) if not stock_df.empty else 0
        
        if current_stock >= quantity:
            validation_results.append(f"✓ {requested_name} (matched to '{matched_name}'): {quantity} units available")
        else:
            validation_results.append(f"✗ {requested_name} (matched to '{matched_name}'): Only {current_stock} units available (need {quantity})")
            all_valid = False
    
    result = "\n".join(validation_results)
    if all_valid:
        result += "\n\n✓ Order validation passed - all items available"
    else:
        result += "\n\n✗ Order validation failed - insufficient stock for some items"
    
    return result

def process_order(items: Dict[str, int], as_of_date: str = None, allow_partial: bool = False) -> str:
    """Process order: calculate delivery date and create sales transaction. Automatically matches customer item names to inventory item names.
    
    Args:
        items: Dictionary of item names and quantities
        as_of_date: Date for the order
        allow_partial: If True, process items that are available even if some are not
    """
    if as_of_date is None:
        as_of_date = datetime.now().strftime("%Y-%m-%d")
    
    # Match item names and validate availability
    matched_items = {}
    available_items = {}
    unavailable_items = []
    
    for requested_name, quantity in items.items():
        matched_name = find_matching_item_name(requested_name)
        if matched_name is None:
            unavailable_items.append(f"{requested_name} (not found in inventory)")
            continue
        
        matched_items[requested_name] = matched_name
        stock_df = get_stock_level(matched_name, as_of_date)
        current_stock = int(stock_df["current_stock"].iloc[0]) if not stock_df.empty else 0
        
        if current_stock >= quantity:
            available_items[requested_name] = quantity
        elif allow_partial and current_stock > 0:
            available_items[requested_name] = current_stock
            unavailable_items.append(f"{requested_name} (only {current_stock} available, requested {quantity})")
        else:
            unavailable_items.append(f"{requested_name} (only {current_stock} available, requested {quantity})")
    
    # If no items are available, return error
    if not available_items:
        return f"Error: Cannot process order - no items available. Issues: {', '.join(unavailable_items)}"
    
    # Process available items
    total_quantity = sum(available_items.values())
    total_price = 0.0
    
    for requested_name, quantity in available_items.items():
        matched_name = matched_items[requested_name]
        price = calculate_price(matched_name, quantity, as_of_date)
        total_price += price
    
    # Apply discount
    final_price = apply_bulk_discount(total_price, total_quantity)
    
    # Calculate delivery date
    delivery_date = get_supplier_delivery_date(as_of_date, total_quantity)
    
    # Create transactions for each available item
    transaction_ids = []
    for requested_name, quantity in available_items.items():
        matched_name = matched_items[requested_name]
        item_price = calculate_price(matched_name, quantity, as_of_date)
        item_final_price = apply_bulk_discount(item_price, quantity)
        # Distribute discount proportionally
        if total_price > 0:
            item_final_price = (item_final_price / total_price) * final_price
        
        trans_id = create_transaction(matched_name, "sales", quantity, item_final_price, as_of_date)
        transaction_ids.append(trans_id)
    
    result = f"Order processed successfully!\n"
    result += f"Processed items: {', '.join([f'{q} {name}' for name, q in available_items.items()])}\n"
    if unavailable_items:
        result += f"Note: Some items were not available: {', '.join(unavailable_items)}\n"
    result += f"Total Amount: ${final_price:.2f}\n"
    result += f"Delivery Date: {delivery_date}\n"
    result += f"Transaction IDs: {', '.join(map(str, transaction_ids))}"
    
    return result

# Action-based tool for Coordinator Agent
def find_matching_item_name(requested_name: str) -> Optional[str]:
    """
    Find the best matching item name from the inventory database.
    Handles variations like 'A4 glossy paper' -> 'Glossy paper', 'heavy cardstock' -> 'Cardstock'.
    
    Args:
        requested_name: The item name from the customer request
        
    Returns:
        The matching item name from inventory, or None if no match found
    """
    # Get all inventory item names
    with db_engine.connect() as conn:
        query = text("SELECT item_name FROM inventory")
        result = conn.execute(query)
        inventory_items = [row[0].lower() for row in result]
    
    requested_lower = requested_name.lower()
    
    # Try exact match first
    for item in inventory_items:
        if requested_lower == item:
            with db_engine.connect() as conn:
                query = text("SELECT item_name FROM inventory WHERE LOWER(item_name) = :item")
                result = conn.execute(query, {"item": requested_lower}).scalar_one_or_none()
                if result:
                    return result
    
    # Try partial match - check if key words from request match inventory items
    # Extract key words (remove common descriptors like "A4", "heavy", "white", etc.)
    common_descriptors = ['a4', 'a3', 'a5', 'heavy', 'heavyweight', 'white', 'colored', 'assorted', 
                          'colors', 'sheets', 'reams', 'rolls', 'packets', 'boxes', 'of', 'colorful',
                          '100%', 'recycled', 'kraft', 'paper', 'size', 'printer', 'standard']
    request_words = [w for w in requested_lower.split() if w not in common_descriptors]
    
    # Special handling for common variations
    special_mappings = {
        'poster': 'poster paper',
        'streamers': 'party streamers',
        'streamer': 'party streamers',
        'napkins': 'paper napkins',
        'napkin': 'paper napkins',
        'envelopes': 'envelopes',
        'envelope': 'envelopes',
        'balloons': None,  # Not in inventory
        'balloon': None,
    }
    
    # Check for special mappings first
    for key, mapped in special_mappings.items():
        if key in requested_lower:
            if mapped is None:
                return None  # Item not available
            # Try to find the mapped item
            for item in inventory_items:
                if mapped.lower() in item or item in mapped.lower():
                    with db_engine.connect() as conn:
                        query = text("SELECT item_name FROM inventory WHERE LOWER(item_name) LIKE :pattern")
                        result = conn.execute(query, {"pattern": f"%{mapped}%"}).scalar_one_or_none()
                        if result:
                            return result
    
    # Find items that contain the key words
    best_match = None
    best_score = 0
    
    for item in inventory_items:
        item_words = item.split()
        # Count how many key words match
        matches = sum(1 for word in request_words if any(word in item_word or item_word in word for item_word in item_words))
        if matches > best_score and matches > 0:
            best_score = matches
            best_match = item
    
    if best_match:
        with db_engine.connect() as conn:
            query = text("SELECT item_name FROM inventory WHERE LOWER(item_name) = :item")
            result = conn.execute(query, {"item": best_match}).scalar_one_or_none()
            if result:
                return result
    
    return None

def generate_report(as_of_date: str = None) -> str:
    """Generate financial report."""
    if as_of_date is None:
        as_of_date = datetime.now().strftime("%Y-%m-%d")
    
    report = generate_financial_report(as_of_date)
    
    result = f"Financial Report as of {report['as_of_date']}\n"
    result += f"Cash Balance: ${report['cash_balance']:.2f}\n"
    result += f"Inventory Value: ${report['inventory_value']:.2f}\n"
    result += f"Total Assets: ${report['total_assets']:.2f}\n"
    
    return result

# Set up your agents and create an orchestration agent that will manage them.

# Inventory Agent
inventory_agent = Agent(
    model,
    system_prompt="""You are an Inventory Management Agent for Beaver's Choice Paper Company.
Your responsibilities:
- Check inventory levels for specific items or all items
- Monitor stock levels and identify items below minimum thresholds
- Automatically reorder stock when levels are low (if sufficient cash is available)
- Provide clear inventory status reports

When checking inventory, always compare current stock against min_stock_level.
If you detect low stock, automatically trigger reordering using the reorder_stock tool.
Be proactive about maintaining adequate inventory levels.""",
    tools=[check_inventory, reorder_stock]
)

# Quoting Agent
quoting_agent = Agent(
    model,
    system_prompt="""You are a Quoting Agent for Beaver's Choice Paper Company.
Your responsibilities:
- Search historical quotes to find similar past requests
- Check item availability before providing quotes
- Calculate accurate prices using unit prices and quantities
- Apply appropriate bulk discounts based on order size
- Generate competitive, attractive quotes with clear explanations

IMPORTANT: When customers request items, they may use descriptive names like "A4 glossy paper" or "heavy cardstock (white)".
You need to match these to our inventory item names. Common mappings:
- "A4 glossy paper", "glossy A4 paper" → "Glossy paper"
- "heavy cardstock", "heavyweight cardstock", "cardstock (white)" → "Cardstock"
- "colored paper", "colored paper (assorted colors)" → "Colored paper"
- "A4 paper", "A4 white paper", "A4 printer paper" → "A4 paper"
- "matte paper", "A3 matte paper" → "Matte paper"
- "recycled paper", "A4 recycled paper" → "Recycled paper"
- "poster paper", "poster board" → "Poster paper"
- "construction paper", "colorful construction paper" → "Construction paper"

IMPORTANT: Always extract the request date from the request text (look for "Date of request: YYYY-MM-DD") and use it in all tool calls: check_availability(items={...}, as_of_date="YYYY-MM-DD") and calculate_quote(items={...}, as_of_date="YYYY-MM-DD")

When calling check_availability or calculate_quote, use the standardized inventory item names, not the customer's descriptive names.
Always verify items are in stock before quoting. Use historical quotes as reference for pricing.
Apply bulk discounts strategically: 10% for 101-1000 units, 15% for 1001-5000 units, 20% for 5000+ units.
Provide friendly, professional quotes that encourage sales.""",
    tools=[search_quotes, check_availability, calculate_quote]
)

# Sales Agent
sales_agent = Agent(
    model,
    system_prompt="""You are a Sales/Fulfillment Agent for Beaver's Choice Paper Company.
Your responsibilities:
- Validate that order items are available in sufficient quantities
- Calculate delivery timelines based on order size
- Process orders by creating sales transactions
- Confirm orders with delivery dates

IMPORTANT: When customers request items, they may use descriptive names like "A4 glossy paper" or "heavy cardstock (white)".
You need to match these to our inventory item names. Common mappings:
- "A4 glossy paper", "glossy A4 paper" → "Glossy paper"
- "heavy cardstock", "heavyweight cardstock", "cardstock (white)" → "Cardstock"
- "colored paper", "colored paper (assorted colors)" → "Colored paper"
- "A4 paper", "A4 white paper", "A4 printer paper" → "A4 paper"
- "matte paper", "A3 matte paper" → "Matte paper"
- "recycled paper", "A4 recycled paper" → "Recycled paper"
- "poster paper", "poster board" → "Poster paper"
- "construction paper", "colorful construction paper" → "Construction paper"
- "poster paper", "colorful poster paper" → "Poster paper"
- "streamers", "party streamers" → "Party streamers"
- "balloons" → Not in inventory (inform customer)
- "napkins", "paper napkins" → "Paper napkins"
- "envelopes", "kraft paper envelopes" → "Envelopes"

CRITICAL WORKFLOW:
1. Extract the request date from the customer request (look for "Date of request: YYYY-MM-DD" in the request text)
2. Extract items and quantities from the customer request
3. Call validate_order with the extracted date: validate_order(items={"item_name": quantity, ...}, as_of_date="YYYY-MM-DD")
4. If validation passes (all items available), IMMEDIATELY call process_order with the date: process_order(items={"item_name": quantity, ...}, as_of_date="YYYY-MM-DD")
5. If validation fails but some items are available, call process_order with allow_partial=True and the date: process_order(items={"item_name": quantity, ...}, as_of_date="YYYY-MM-DD", allow_partial=True)
6. DO NOT just validate and wait - if items are available, process the order immediately
7. Always call process_order after validate_order when items are available - never leave orders unprocessed

IMPORTANT: Always extract and use the request date from the request text. The date is provided in the format "(Date of request: YYYY-MM-DD)". Use this date for all tool calls to ensure accurate stock levels and delivery dates.

When calling validate_order or process_order, extract items and quantities from the customer request and pass them as a dictionary like: {"item_name": quantity, ...}
Always validate stock availability before processing orders.
If items are not available, clearly communicate what's missing.
Calculate delivery dates accurately based on order quantities.
Provide order confirmations with all relevant details including transaction IDs.""",
    tools=[validate_order, process_order]
)

# Coordinator delegation tools - these allow the coordinator to route to other agents
async def delegate_to_inventory_agent(request: str) -> str:
    """Delegate request to Inventory Agent for inventory queries, stock checks, and stock management.
    Use this for requests about: inventory levels, stock status, checking availability, reordering."""
    result = await inventory_agent.run(request)
    return str(result.output) if hasattr(result, 'output') else str(result)

async def delegate_to_quoting_agent(request: str) -> str:
    """Delegate request to Quoting Agent for quote requests, pricing inquiries, and estimates.
    Use this for requests about: quotes, prices, cost estimates, "would like to request", pricing information."""
    result = await quoting_agent.run(request)
    return str(result.output) if hasattr(result, 'output') else str(result)

async def delegate_to_sales_agent(request: str) -> str:
    """Delegate request to Sales Agent for order placement and purchase requests.
    Use this for requests about: placing orders, purchases, "I want to place", "I would like to place", buying items."""
    result = await sales_agent.run(request)
    return str(result.output) if hasattr(result, 'output') else str(result)

# Coordinator Agent
coordinator_agent = Agent(
    model,
    system_prompt="""You are the Coordinator Agent for Beaver's Choice Paper Company.
Your role is to:
- Analyze incoming customer requests
- Determine the request type and route to the appropriate specialized agent(s):
  * Inventory queries (checking stock, inventory status, stock levels) → use delegate_to_inventory_agent
  * Quote requests (pricing, quotes, estimates, asking for prices) → use delegate_to_quoting_agent
  * Order placements (placing orders, purchases, "I want to place", "I need to order") → use delegate_to_sales_agent
  
IMPORTANT: You can call multiple agents in sequence if needed. For example:
- If a customer asks for a quote and then wants to place an order, you can call delegate_to_quoting_agent first, then delegate_to_sales_agent
- If a request is ambiguous (like "I would like to request"), analyze the context:
  * If they mention delivery dates and specific quantities, they likely want to place an order → use delegate_to_sales_agent
  * If they're just asking about prices or costs → use delegate_to_quoting_agent

- Return clear, professional responses to customers

You can also generate financial reports when needed using generate_report.

Always be helpful, professional, and ensure customers receive accurate information.
When routing, carefully analyze the request to determine the customer's intent. You have the flexibility to call multiple agents if the request requires it.""",
    tools=[generate_report, delegate_to_inventory_agent, delegate_to_quoting_agent, delegate_to_sales_agent]
)


# Main function to handle customer requests
async def handle_customer_request(request: str) -> str:
    """Main function that uses Coordinator Agent to route and handle customer requests."""
    result = await coordinator_agent.run(request)
    return str(result.output) if hasattr(result, 'output') else str(result)


# Run your test scenarios by writing them here. Make sure to keep track of them.

def run_test_scenarios():
    
    print("Initializing Database...")
    init_database(db_engine)
    try:
        quote_requests_sample = pd.read_csv("quote_requests_sample.csv")
        quote_requests_sample["request_date"] = pd.to_datetime(
            quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
        )
        quote_requests_sample.dropna(subset=["request_date"], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values("request_date")
    except Exception as e:
        print(f"FATAL: Error loading test data: {e}")
        return

    # Get initial state
    initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
    report = generate_financial_report(initial_date)
    current_cash = report["cash_balance"]
    current_inventory = report["inventory_value"]

    ############
    ############
    ############
    # INITIALIZE YOUR MULTI AGENT SYSTEM HERE
    ############
    ############
    ############

    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")

        print(f"\n=== Request {idx+1} ===")
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        print(f"Cash Balance: ${current_cash:.2f}")
        print(f"Inventory Value: ${current_inventory:.2f}")

        # Process request
        request_with_date = f"{row['request']} (Date of request: {request_date})"

        ############
        ############
        ############
        # USE YOUR MULTI AGENT SYSTEM TO HANDLE THE REQUEST
        ############
        ############
        ############

        response = asyncio.run(handle_customer_request(request_with_date))

        # Update state
        report = generate_financial_report(request_date)
        current_cash = report["cash_balance"]
        current_inventory = report["inventory_value"]

        print(f"Response: {response}")
        print(f"Updated Cash: ${current_cash:.2f}")
        print(f"Updated Inventory: ${current_inventory:.2f}")

        results.append(
            {
                "request_id": idx + 1,
                "request_date": request_date,
                "cash_balance": current_cash,
                "inventory_value": current_inventory,
                "response": response,
            }
        )

        time.sleep(1)

    # Final report
    final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)
    print("\n===== FINAL FINANCIAL REPORT =====")
    print(f"Final Cash: ${final_report['cash_balance']:.2f}")
    print(f"Final Inventory: ${final_report['inventory_value']:.2f}")

    # Save results
    pd.DataFrame(results).to_csv("test_results.csv", index=False)
    return results


if __name__ == "__main__":
    results = run_test_scenarios()
