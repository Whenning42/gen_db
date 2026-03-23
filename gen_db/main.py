import sqlite3
from dataclasses import dataclass

import numpy as np

from gen_db.distributions import (
    CategoryDist,
    Map,
    PowerLaw,
    Sample,
    SampleList,
    Uniform,
)
from gen_db.generation import Gen
from gen_db.generators import (
    HOBBIES,
    PRODUCT_CATEGORIES,
    CityNames,
    CompanyNames,
    PersonNames,
    PostalCodes,
    ProductNames,
    StreetAddresses,
)


def _vectorized_choice(dists):
    """Given an (N, M) array of row-wise probability weights, return N sampled column indices."""
    cdf = np.cumsum(dists, axis=1)
    u = np.random.rand(dists.shape[0], 1)
    return np.argmax(u < cdf, axis=1)


NUM_CITIES = 30
NUM_COMPANIES = 100
NUM_PEOPLE = 200
NUM_PRODUCTS = 50
NUM_ORDERS = 300


def gen_cities(num_cities):
    city_gen = Gen(
        name=CityNames,
        population=PowerLaw(2, 10_000, 100_000),
        postal_code=PostalCodes(),
    )
    return city_gen.generate(num_cities)


def gen_companies(num_companies, cities):
    def get_revenue_fn(num_employees):
        N = num_employees.shape[0]
        return num_employees * np.random.randint(75, 200, N)

    num_employees = PowerLaw(2, 10, 10_000)
    company_gen = Gen(
        name=CompanyNames,
        city=Sample(cities["id"], cities["population"]),
        street_address=StreetAddresses,
        num_employees=num_employees,
        revenue=Map(get_revenue_fn, num_employees),
        num_products=PowerLaw(2, 1, 100),
        product_category_dist=CategoryDist(len(PRODUCT_CATEGORIES)),
        hidden_fields=["num_products", "product_category_dist"],
    )
    return company_gen.generate(num_companies)


def gen_people(num_people, cities, companies):
    def get_employer(employer, is_employed):
        employer[is_employed == False] = -1  # noqa
        return employer

    def get_salary(salary, is_employed):
        salary[is_employed == False] = 0  # noqa
        return salary

    is_employed = Sample([False, True], [0.3, 0.7])
    employer_dist = Sample(companies.id, companies.num_employees)
    people_gen = Gen(
        name=PersonNames,
        age=Uniform(np.arange(18, 99)),
        home_city=Sample(cities["id"], cities["population"]),
        employer=Map(get_employer, employer_dist, is_employed),
        salary=Map(get_salary, Uniform(np.arange(50, 101)), is_employed),
        hobbies=SampleList(HOBBIES, 1, 5),
        # 'work_city' and 'friend' are populated below.
    )
    df = people_gen.generate(num_people)
    df["friend"] = Uniform(df["id"]).sample(len(df))

    # Look up employer's city; unemployed people get -1
    company_city = companies.set_index("id")["city"]
    df["work_city"] = df["employer"].map(company_city).fillna(-1).astype(int)
    return df


def gen_products(num_products, cities, companies, people):

    def get_category(manufacturer_idx):
        # Stack object-dtype Series of per-company weight vectors into (N, M) array
        dists = np.stack(companies.loc[manufacturer_idx, "product_category_dist"])
        return np.array(PRODUCT_CATEGORIES)[_vectorized_choice(dists)]

    def get_sales(price):
        raw = PowerLaw(1.6, 1_000, 100_000).sample(len(price))
        return np.floor(raw / price)

    price = Uniform(np.arange(1, 60))
    manufacturer_dist = Sample(
        companies["id"],
        companies["num_products"],
    )
    product_gen = Gen(
        name=ProductNames,
        manufacturer=manufacturer_dist,
        supplier=Sample(companies.id, companies.num_products),
        made_in=Sample(cities["id"], cities["population"]),
        designer=Uniform(people["id"]),
        category=Map(get_category, manufacturer_dist),
        price=price,
        total_sales=Map(get_sales, price),
    )
    return product_gen.generate(num_products)


def gen_orders(num_orders, cities, companies, people, products):
    buying_power = people.salary + 50
    order_gen = Gen(
        buyer=Sample(people.id, buying_power),
        sales_person=Uniform(people.id),
        product=Sample(
            products.id,
            products.total_sales,
        ),
        bought_in=Sample(cities["id"], cities["population"]),
        retailer=Sample(companies["id"], companies["revenue"]),
        quantity=PowerLaw(2, 1, 50),
        date=Uniform(np.arange(1, 366)),
    )
    return order_gen.generate(num_orders)


def _make_export_table(table):
    """Prepare a table for export by dropping hidden fields and converting
    list-valued columns to comma-separated strings."""
    hidden = table.attrs.get("hidden_fields", set())
    table = table.drop(columns=[c for c in hidden if c in table.columns])
    for col in table.columns:
        if (
            table[col].dtype == object
            and len(table) > 0
            and isinstance(table[col].iloc[0], list)
        ):
            table[col] = table[col].apply(lambda x: ",".join(str(v) for v in x))
    return table


def _format_table_as_csv(table) -> str:
    """Format a table as a CSV string. Preprocessed by _make_export_table."""
    return _make_export_table(table).to_csv(index=False)


def _export_table_to_sql(table, table_name, out_db_path) -> None:
    """Write a table to a SQLite database. Preprocessed by _make_export_table."""
    conn = sqlite3.connect(out_db_path)
    _make_export_table(table).to_sql(table_name, conn, if_exists="replace", index=False)
    conn.close()


def _format_table_as_txt(table, table_name) -> str:
    """Wrap a table's CSV in XML-style tags. Preprocessed by _make_export_table."""
    csv = _format_table_as_csv(table)
    return f'<table name="{table_name}">\n{csv}</table name="{table_name}">\n'


if __name__ == "__main__":
    cities = gen_cities(NUM_CITIES)
    companies = gen_companies(NUM_COMPANIES, cities)
    people = gen_people(NUM_PEOPLE, cities, companies)
    products = gen_products(NUM_PRODUCTS, cities, companies, people)
    orders = gen_orders(NUM_ORDERS, cities, companies, people, products)

    for table in [cities, companies, people, products, orders]:
        print(_format_table_as_csv(table))

    tables = [
        (cities, "cities"),
        (companies, "companies"),
        (people, "people"),
        (products, "products"),
        (orders, "orders"),
    ]

    DB_PATH = "./out/tmp.db"
    TXT_PATH = "./out/tmp.txt"
    with open(TXT_PATH, "w") as f:
        for table, name in tables:
            _export_table_to_sql(table, name, DB_PATH)
            f.write(_format_table_as_txt(table, name) + "\n")

    SCHEMA_PATH = "./out/tmp_schema.txt"
    with open(SCHEMA_PATH, "w") as f:
        for table, name in tables:
            table = table.iloc[:0]
            f.write(_format_table_as_txt(table, name) + "\n")

    # TODO: Build a datastructure of joinable ids between the tables.
    # - IDs shared across tables are equijoinable. Otherwise, I don't
    #   think we have any other first-order join candidates.
    # - Non-trivial value based second order joins could be interesting
    #   e.g. which people spent more than 1/2 of their salary on a purchase

    # Query generator:
    # - Start with some tables
    # - Figure out a join topology over the tables
    # - Sprinkle in aggregations where desired
    # - Add filters / projects / maps

    # Query Analyzer:
    # - Push filters / projects to the front
    # - Analyze possible inner join orders
    # - Quantify the cost of the query in terms
    #   of input and output num rows / fields / characters etc

    # Aggregation Functions:
    # - COUNT / COUNT(DISINCT)
    # - SUM / AVG / MIN / MAX
    # - STRING_AGG
    # - PERCENTILE_CONT
    # - MODE

    # Joinables:
    # - IDs:
    #   - City IDs:
    #     - city.id, company.city_id, person.work_city, person.home_city, products.made_in,
    #       orders.bought_in
    #   - Company IDs:
    #     - company.id, people.employer, product.manufacturer, product.supplier, order.retailer
    #   - People IDs:
    #     - people.id, orders.buyer, order.sales_person
    #   - Product IDs:
    #     - product.id, orders.product
    #
    # - Strings:
    #   - *.name
    #    - company.street_address
    #    - hobbies (a joined list)
    #    - product category
    #
    # - Ints:
    #   - person.salary, product.price, order.date, order.quantity
    #
    # We should restrict ourselves to just ID equijoins for now.
    # The distributions of the other stuff is just too complex.
    # We can support anything other than cross-joins.
    # Just need a generator than knows how to express semi and anti joins
    # in terms of inner and left joins.

    # A simple model of joins is to build a join graph, a graph
    # with nodes as tables, and edges labeled with column pairs that can be
    # joined between the tbles.
    #
    # Then query generation can be:
    #
    # Bag Generation:
    # - Join / Union
    # - Filter
    # - Aggregate
    # - Distinct
    #
    # Compose Generated Bags:
    # - We can compose randomly with replacement.
    # - This does run the risk of us not using some results though
    # - Is there a clean way to make sure we use all of our results?
    # - We can use a mix and match algorithm. Randomly generate bags,
    #   then merge the bags down to a final output bag. However, it's
    #   actually pretty easy to
    #
    # Materialize Output:
    # - Project fields
    # - Order by / Limit
