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
    )
    return people_gen.generate(num_people)


def gen_products(num_products, companies):

    def get_category(manufacturer_idx):
        # Stack object-dtype Series of per-company weight vectors into (N, M) array
        dists = np.stack(companies.loc[manufacturer_idx, "product_category_dist"])
        return np.array(PRODUCT_CATEGORIES)[_vectorized_choice(dists)]

    def get_sales(price):
        raw = PowerLaw(1.6, 1_000, 100_000).sample(len(price))
        return np.floor(raw / price)

    price = Uniform(np.arange(1, 11))
    manufacturer_dist = Sample(
        companies.index,
        companies.num_products,
    )
    product_gen = Gen(
        name=ProductNames,
        manufacturer=manufacturer_dist,
        category=Map(get_category, manufacturer_dist),
        price=price,
        total_sales=Map(get_sales, price),
    )
    return product_gen.generate(num_products)


def gen_orders(num_orders, people, products):
    buying_power = people.salary + 50
    order_gen = Gen(
        buyer=Sample(people.id, buying_power),
        product=Sample(
            products.id,
            products.total_sales,
        ),
        quantity=PowerLaw(1.3, 1, 10),
        date=Uniform(np.arange(1, 366)),
    )
    return order_gen.generate(num_orders)


def _make_export_table(table):
    """Prepare a table for export by dropping hidden fields and converting
    list-valued columns to comma-separated strings."""
    hidden = table.attrs.get("hidden_fields", set())
    table = table.drop(columns=[c for c in hidden if c in table.columns])
    for col in table.columns:
        if table[col].dtype == object and isinstance(table[col].iloc[0], list):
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
    products = gen_products(NUM_PRODUCTS, companies)
    orders = gen_orders(NUM_ORDERS, people, products)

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
