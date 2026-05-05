from sqlalchemy import (
    BigInteger, Boolean, Column, Date, ForeignKey,
    Integer, Numeric, String, UniqueConstraint,
)
from sqlalchemy.orm import relationship
from database import Base


class Product(Base):
    __tablename__ = "products"

    id   = Column(Integer, primary_key=True)
    sku  = Column(String, unique=True, nullable=False, index=True)
    name = Column(String(512), nullable=True)

    daily_stats = relationship("WarehouseDaily", back_populates="product")

    def __repr__(self):
        return f"<Product sku={self.sku}>"

    
class Warehouse(Base):
    __tablename__ = "warehouses"

    id        = Column(Integer, primary_key=True)
    name      = Column(String, unique=True, nullable=False, index=True)
    region_id = Column(
        Integer,
        nullable=False,
        default=1,
        index=True,
        comment="Номер региона r_i: склады с одинаковым region_id считаются локальными",
    )

    daily_stats = relationship("WarehouseDaily", back_populates="warehouse")

    def __repr__(self):
        return f"<Warehouse name={self.name} region={self.region_id}>"


class WarehouseDaily(Base):
    """
    Дневная статистика: один товар × один склад × одна дата.
    Уникальность: (product_id, warehouse_id, date).
    """
    __tablename__ = "warehouse_daily"
    __table_args__ = (
        UniqueConstraint(
            "product_id", "warehouse_id", "date",
            name="uq_warehouse_daily",
        ),
    )

    id           = Column(Integer, primary_key=True)
    product_id   = Column(Integer, ForeignKey("products.id"), nullable=False, index=True)
    warehouse_id = Column(Integer, ForeignKey("warehouses.id"), nullable=False, index=True)
    date         = Column(Date, nullable=False, index=True)

    orders         = Column(Integer)
    quantity       = Column(Integer)
    price          = Column(Numeric(12, 2))
    discount       = Column(Numeric(5, 2))
    proceeds       = Column(Numeric(14, 2))
    weighted_price = Column(Numeric(12, 2))
    is_oos         = Column(Boolean, default=False)

    product   = relationship("Product",   back_populates="daily_stats")
    warehouse = relationship("Warehouse", back_populates="daily_stats")

    def __repr__(self):
        return f"<WarehouseDaily wh={self.warehouse_id} date={self.date}>"